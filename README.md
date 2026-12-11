# Grounded or not

A local CLI checks each factual claim in a short English support reply against a supplied policy. The whole reply passes only when every claim is supported. A mixed reply fails, and the output identifies the promise that caused the failure.

[Try the live demo](https://annad25-grounded-or-not.streamlit.app/)

## Run the demo

With [uv](https://docs.astral.sh/uv/) installed, run this one command from the repository folder in Command Prompt, PowerShell, or a Unix shell.

~~~sh
uv run python checker.py --demo
~~~

Expect **PASS, FAIL, FAIL**. The demo exits successfully after displaying all three examples. The first run installs dependencies and downloads about 577 MB of model files. Subsequent checks run locally on CPU and work offline.

Run the automated tests against the same model.

~~~sh
uv run python -m unittest -v
~~~

Expect `OK`. To open the Streamlit interface locally, run `uv run streamlit run streamlit_app.py`.

## Check your own policy and reply

Save each input in a separate UTF-8 text file. Pass the paths to `--reference` and `--answer`. A file check exits with code 0 for PASS and 1 for FAIL.

For a runnable refund example, paste these three lines into **Windows Command Prompt (cmd.exe)** from the repository folder. The first two lines write sample files in your temporary folder.

~~~bat
>"%TEMP%\grounded-refund-policy.txt" echo We refund unopened items returned within 14 days of delivery. Opened items and late returns are ineligible for refunds.
>"%TEMP%\grounded-refund-reply.txt" echo You can get a refund if you return an unopened item within 14 days of delivery.
uv run python checker.py --reference "%TEMP%\grounded-refund-policy.txt" --answer "%TEMP%\grounded-refund-reply.txt"
~~~

Expect **PASS**. To check your own text, edit those files and rerun the last line, or replace the quoted paths with your own. If you already activated the project's virtual environment, `python checker.py` works in place of `uv run python checker.py`.

Remove “unopened” from the reply and rerun the last command. Expect **FAIL** because the reply promises a refund based on timing alone. Replace the reply with “An item must be unopened to qualify for a refund.” Expect **PASS** because it correctly states a prerequisite.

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

For common refund and exchange promises, the checker also compares the circumstances described by the reply with the qualifying conditions in the policy passage. This second entailment check handles simple “if”, “when”, and “refund for an item” phrasing. Other sentence structures and rules assembled from multiple passages can still slip through.

## Where it breaks

In a manual check, “Couriers accept parcels weighing up to 10 kg” made the model label “Couriers accept parcels weighing 9 kg” as contradicted. The model can also miss compound claims with shared subjects or qualifications spread across paragraphs. I would add a numeric comparison check for quantities and units, starting with tests below, at, and above the stated limit.
