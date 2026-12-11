"""Check short English support replies against a supplied policy."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import sys
import textwrap

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent
MODEL = "cross-encoder/nli-deberta-v3-small"
# Public Hugging Face commit that pins the weights, tokenizer and label mapping.
MODEL_COMMIT = "fa2804872c3b4bd748f38c0185cc85775361e735"
# Require a clear model preference before asserting support or contradiction.
DECISION_THRESHOLD = 0.80


def model_file(filename):
    options = dict(repo_id=MODEL, revision=MODEL_COMMIT, filename=filename,
                   cache_dir=ROOT / ".model-cache")
    try:
        return hf_hub_download(**options, local_files_only=True)
    except LocalEntryNotFoundError:
        return hf_hub_download(**options)


class EntailmentModel:
    def __init__(self):
        config = json.loads(Path(model_file("config.json")).read_text(encoding="utf-8"))
        self.labels = config["id2label"]
        self.max_tokens = config["max_position_embeddings"]
        self.tokenizer = Tokenizer.from_file(model_file("tokenizer.json"))
        self.tokenizer.no_truncation()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(model_file("onnx/model.onnx"), options,
                                            providers=["CPUExecutionProvider"])

    def classify(self, passage, claim):
        pair = self.tokenizer.encode(passage, claim)
        if len(pair.ids) > self.max_tokens:
            raise ValueError(f"Policy paragraph and claim exceed {self.max_tokens} tokens. "
                             "Split the policy into shorter paragraphs or shorten the reply.")
        fields = {"input_ids": pair.ids, "attention_mask": pair.attention_mask,
                  "token_type_ids": pair.type_ids}
        inputs = {item.name: np.array([fields[item.name]], dtype=np.int64)
                  for item in self.session.get_inputs()}
        logits = self.session.run(None, inputs)[0][0]
        weights = np.exp(logits - logits.max())
        best = int(logits.argmax())
        return self.labels[str(best)], float(weights[best] / weights.sum())


# Split clear independent clauses. Leave an ambiguous qualifier attached.
COORDINATION = re.compile(
    r",?\s+(?:and|but)\s+(?=(?:you|we|they|it|he|she|there)\s+|(?:[\w'-]+\s+){1,5}"
    r"(?:am|is|are|was|were|can|could|may|must|will|shall|should|has|have|do|does)\b)",
    re.IGNORECASE,
)
CONDITION = re.compile(r"\b(if|unless|when|until|provided|except)\b", re.IGNORECASE)
QUALIFYING_SENTENCE = re.compile(
    r"^(?:however|except|unless|only|but|this|that|these|those|it|they|otherwise)\b",
    re.IGNORECASE,
)


def policy_passages(reference):
    passages = []
    for paragraph in re.split(r"\n\s*\n", reference.strip()):
        sentences = re.split(r"(?<=[.!?])\s+", paragraph.strip())
        if any(QUALIFYING_SENTENCE.match(s) for s in sentences[1:]):
            passages.append(paragraph.strip())
        else:
            passages.extend(s for s in sentences if s)
    return passages


def extract_claims(answer):
    claims = []
    for sentence in re.split(r"(?<=[.!?])\s+|;\s*|\n\s*\n", answer.strip()):
        sentence = " ".join(sentence.split())
        if sentence:
            prefix = ""
            initial_condition = re.match(r"^((?:If|When|Unless)\b[^,]+,\s+)(.+)$",
                                         sentence, re.IGNORECASE)
            if initial_condition:
                prefix, sentence = initial_condition.groups()
            clauses = [sentence] if CONDITION.search(sentence) else COORDINATION.split(sentence)
            # A short left fragment can be part of a compound subject, e.g. "Red
            # and blue boxes are accepted." Keep it together if the split is unclear.
            if any(len(part.split()) < 2 for part in clauses):
                clauses = [sentence]
            claims.extend(prefix + clause for clause in clauses)
    return claims


@dataclass
class Finding:
    claim: str
    verdict: str
    evidence: str = ""
    reason: str = ""


def conditional_parts(text):
    """Return (outcome, circumstances) for simple 'if/when' clauses."""
    text = text.strip().rstrip(".!?")
    leading = re.fullmatch(r"(?:if|when)\s+(.+?),\s*(.+)", text, re.I)
    if leading:
        return leading[2], leading[1]
    parts = re.split(r"\s+(?:if|when)\s+", text, maxsplit=1, flags=re.I)
    if len(parts) == 2:
        return tuple(parts)
    return text, ""


def eligibility_conditions(claim, passage):
    """Extract comparable conditions only for a positive refund/exchange offer."""
    outcome, stated = conditional_parts(claim)
    offer = re.search(r"\b(?:can (?:get|receive)|qualif(?:y|ies) for|eligible for|"
                      r"will (?:get|receive)) (?:an? |the )?(refund|exchange)\b", outcome, re.I)
    if not offer or re.search(r"\b(?:not|never|must|require[sd]?|only)\b", outcome, re.I):
        return None
    if not stated:
        item_description = re.fullmatch(r"\s+for\s+(.+)", outcome[offer.end():], re.I)
        if not item_description:
            return None
        stated = item_description[1]
    benefit = offer[1].lower()
    rule, required = conditional_parts(passage)
    if required:
        if not re.search(rf"\b{benefit}s?\b", rule, re.I):
            return None
    else:
        # "We refund unopened items returned within 14 days" embeds the
        # eligibility conditions in the description of qualifying items.
        embedded = re.fullmatch(rf"we {benefit} (.*\b(?:items?|products?|orders?|purchases?)\b.*)",
                                rule, re.I)
        match = embedded or re.fullmatch(rf"{benefit}s require (.+)", rule, re.I)
        if not match:
            return None
        required = match[1]
    # Both conditional clauses describe the same hypothetical customer.
    return tuple(re.sub(r"^you\b", "Customers", side, flags=re.I) for side in (stated, required))


def conditions_hold(stated, required, model):
    # Every alternative advertised by the reply must meet the policy.
    for alternative in re.split(r"\s+or\s+", stated, flags=re.I):
        label, score = model.classify(alternative, required)
        if label != "entailment" or score < DECISION_THRESHOLD:
            return False
    return True


def check_claim(claim, passages, model):
    evidence = {}
    insufficient_rule = None
    for passage in passages:
        label, score = model.classify(passage, claim)
        if label == "neutral" or score < DECISION_THRESHOLD:
            continue
        if label == "entailment":
            conditions = eligibility_conditions(claim, passage)
            if conditions:
                if not conditions_hold(*conditions, model):
                    insufficient_rule = Finding(
                        claim, "unsupported", passage,
                        "The reply's conditions do not establish eligibility under this rule.",
                    )
                    continue
                if re.match(r"^(refunds|exchanges) require\b", passage, re.I):
                    insufficient_rule = Finding(
                        claim, "unsupported", passage,
                        "This rule states prerequisites but does not guarantee eligibility.",
                    )
                    continue
        if label not in evidence or score > evidence[label][0]:
            evidence[label] = (score, passage)
    if len(evidence) == 2:
        return Finding(claim, "unsupported", "Conflicting passages:\n"
                       + "\n".join(item[1] for item in evidence.values()))
    if "entailment" in evidence:
        return Finding(claim, "supported", evidence["entailment"][1])
    if "contradiction" in evidence:
        return Finding(claim, "contradicted", evidence["contradiction"][1])
    if insufficient_rule:
        return insufficient_rule
    return Finding(claim, "unsupported")


def check(reference, answer, model):
    passages = policy_passages(reference)
    claims = extract_claims(answer)
    if not passages or not claims:
        raise ValueError("The policy and the answer must both contain text.")
    findings = [check_claim(claim, passages, model) for claim in claims]
    passed = all(item.verdict == "supported" for item in findings)
    return passed, findings


def print_wrapped(text, indent=""):
    width = max(len(indent) + 1, min(88, shutil.get_terminal_size().columns - 1))
    for line in text.splitlines():
        print(textwrap.fill(line, width=width, initial_indent=indent, subsequent_indent=indent))


def print_result(passed, findings):
    verdict = "PASS" if passed else "FAIL"
    supported = sum(item.verdict == "supported" for item in findings)
    print(f"Reply verdict: {verdict} ({supported}/{len(findings)} claims supported)")
    for number, item in enumerate(findings, 1):
        print(f"  Claim {number} [{item.verdict}]")
        print_wrapped(item.claim, indent="    ")
        if item.reason:
            print_wrapped(item.reason, indent="    ")
        if item.evidence:
            print_wrapped("Evidence: " + item.evidence, indent="    ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="run the three bundled examples")
    parser.add_argument("--reference", type=Path, help="UTF-8 policy file")
    parser.add_argument("--answer", type=Path, help="UTF-8 reply file")
    args = parser.parse_args()
    if args.demo and (args.reference or args.answer):
        parser.error("use --demo alone")
    if not args.demo and not (args.reference and args.answer):
        parser.error("supply --demo or both --reference and --answer")
    try:
        if args.demo:
            data = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))
            model = EntailmentModel()
            print("Reference policy")
            print_wrapped(data["reference"], indent="  ")
            for number, example in enumerate(data["examples"], 1):
                print(f"\nExample {number}: {example['name']}")
                print_result(*check(data["reference"], example["answer"], model))
            return 0
        reference = args.reference.read_text(encoding="utf-8-sig")
        answer = args.answer.read_text(encoding="utf-8-sig")
        passed, findings = check(reference, answer, EntailmentModel())
        print_result(passed, findings)
        return 0 if passed else 1
    except (OSError, ValueError) as error:
        parser.exit(2, f"Cannot check reply: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
