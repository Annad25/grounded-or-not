# Grounded or not

A local CLI checks each factual claim in a short English support reply against a supplied policy. The whole reply passes only when every claim is supported. A mixed reply fails, and the output identifies the promise that caused the failure.

## Run

With [uv](https://docs.astral.sh/uv/) installed, run the three original examples from this directory.

~~~sh
uv run python checker.py --demo
~~~

To open the interactive demo locally, run `uv run streamlit run streamlit_app.py`. It opens with the mixed reply ready to check.

The first run installs the Python dependencies and downloads about 577 MB of pinned model files into the ignored `.model-cache` directory. Subsequent checks run locally on CPU and work offline. No API key is required.

Use the following commands to check your own UTF-8 files and run the tests against the real model.

~~~sh
uv run python checker.py --reference policy.txt --answer reply.txt
uv run python -m unittest -v
~~~

For a file check, exit code 0 means PASS and 1 means FAIL. Invalid input produces an error. The demo exits successfully after displaying all three outcomes.

## Example

The policy lets customers reschedule a parcel pickup by messaging support. The mixed reply adds a promise about a packing box.

~~~text
Example 3: Mixed reply
Reply verdict: FAIL (1/2 claims supported)
  Claim 1 [supported]
    You can message support to reschedule your parcel pickup
    Evidence: Customers can move a parcel pickup to a different day by
    messaging the support team.
  Claim 2 [unsupported]
    the courier will provide a complimentary packing box.
~~~

## How it decides

The CLI splits replies into sentences and simple independent clauses. It checks each claim against each policy sentence with a pinned [DeBERTa natural language inference model](https://huggingface.co/cross-encoder/nli-deberta-v3-small). A paragraph stays together when a later sentence begins with a qualifier such as “However”. The policy is the premise and the claim is the hypothesis.

An entailment or contradiction score of at least 0.80 earns the corresponding verdict and an exact evidence passage. The threshold is a conservative heuristic. Neutral results, low scores, and conflicting evidence yield **unsupported**. This means the checker could not establish the claim from the document. The checker rejects passage–claim pairs longer than the model's 512-token limit.

## Where it breaks

In a manual check, “Couriers accept parcels weighing up to 10 kg” made the model label “Couriers accept parcels weighing 9 kg” as contradicted. The model can also miss compound claims with shared subjects or qualifications spread across paragraphs. I would add a numeric comparison check for quantities and units, starting with tests below, at, and above the stated limit.
