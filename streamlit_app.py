import json

import streamlit as st

from checker import ROOT, EntailmentModel, check


@st.cache_resource(show_spinner="Loading the entailment model…")
def load_model():
    return EntailmentModel()


st.set_page_config(page_title="Grounded or not", layout="centered")
st.title("Grounded or not")
st.write("Check whether a policy supports each claim in a customer support reply.")
st.markdown("[View source on GitHub](https://github.com/Annad25/grounded-or-not)")

examples = json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))
mixed = next(example for example in examples["examples"] if example["name"] == "Mixed reply")
with st.form("check_reply"):
    reference = st.text_area("Reference policy", examples["reference"], height=110)
    answer = st.text_area("Assistant reply", mixed["answer"], height=110)
    submitted = st.form_submit_button("Check reply", type="primary")

if submitted:
    if not reference.strip() or not answer.strip():
        st.warning("Enter both a policy and a reply.")
    else:
        try:
            with st.spinner("Checking claims…"):
                passed, findings = check(reference, answer, load_model())
        except ValueError as error:
            st.error(str(error))
        else:
            supported = sum(item.verdict == "supported" for item in findings)
            verdict = "PASS" if passed else "FAIL"
            report = st.success if passed else st.error
            report(f"**{verdict}** · {supported} of {len(findings)} claims supported")
            for item in findings:
                with st.container(border=True):
                    st.markdown(f"**{item.verdict.capitalize()}**")
                    st.text(item.claim)
                    if item.reason:
                        st.caption(item.reason)
                    if item.evidence:
                        st.caption("Policy evidence")
                        st.text(item.evidence)
