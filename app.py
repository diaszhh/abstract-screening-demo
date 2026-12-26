"""Demo of the capstone project: which records of a systematic review should a person read first?
Run it on the computer, from the course folder: .venv/bin/streamlit run Final_demo/app.py"""
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Reading list for a systematic review", page_icon="📚", layout="wide")
with st.spinner("Loading the model. The first visit takes about a minute."):
    from screener import CUT, HERE, MAX_ROWS, PAST, READ, one_record, reading_list

EXAMPLES = pd.read_csv(HERE / "examples.csv", keep_default_na=False)
memory = st.session_state                                           # Streamlit runs this file again after every click


def show(answer):
    st.subheader("A person should read it" if answer["warning"] else "Read it" if answer["read"] else "Can be skipped")
    st.text(answer["title"])                                        # the answer stays on the page when the form is edited
    if answer["warning"]:
        st.warning(answer["warning"])
    st.write(f"On the reading list of the review it would stand **{answer['place']:.0%}** from the top. The list is read down to {READ:.0%}.")
    st.html(f"""<div style="position: relative; height: 12px; border-radius: 6px; margin: 6px 0;
                            background: linear-gradient(90deg, #257de0 {READ:.1%}, rgba(128, 128, 128, .3) {READ:.1%})">
                  <div style="position: absolute; left: {answer['place']:.1%}; top: -6px; width: 4px; height: 24px; margin-left: -2px; border-radius: 2px; background: currentColor"></div></div>
                <div style="display: flex; justify-content: space-between; font-size: .85rem; opacity: .75"><span>read first</span><span>can be skipped</span></div>""")
    st.write(f"Score {answer['score']:.3f} (not a probability), cut-off {CUT:.3f}. Of the 100 training records with the closest scores, **{answer['similar']}** went on to the full-text check.")


def fill_example():
    if memory.example:
        row = EXAMPLES[EXAMPLES.label == memory.example].iloc[0]
        memory.title, memory.abstract, memory.answer = row.title, row.abstract, None


st.header("Which papers should be read first?")
st.write("A systematic review asks: **how accurately do models recognise stress or burnout from the face?** The search finds many more papers than fit. "
         "This model puts them in order, so that a person reads the promising ones first and can stop earlier.")
one, many = st.tabs(["One record", "List of records"])

with one:
    st.pills("Examples (invented)", EXAMPLES.label[:4].tolist(), key="example", on_change=fill_example)
    left, right = st.columns(2, gap="large")
    with left, st.form("record"):
        title = st.text_input("Title", key="title", max_chars=1000)
        abstract = st.text_area("Abstract, in English", key="abstract", height=210, max_chars=20000, placeholder="Paste a published abstract, usually 100 to 300 words.")
        if st.form_submit_button("Check the record", type="primary", width="stretch"):
            memory.answer = None
            try:
                memory.answer = one_record(title, abstract)
            except ValueError as error:
                st.error(str(error))
    with right:
        if memory.get("answer"):
            show(memory.answer)
        else:
            st.write("The answer of the model appears here.")

with many:
    st.write(f"Upload a CSV file with the columns **title** and **abstract**, up to {MAX_ROWS} records. You get it back in reading order. "
             "Rows without a title are left out, and columns named place, score, decision or warning are replaced.")
    file = st.file_uploader("CSV file", type="csv", on_change=lambda: memory.update(list=None))         # the old list belongs to the old file
    own, example, _ = st.columns([1, 1, 2])
    use_own = own.button("Make the reading list", type="primary", disabled=file is None, width="stretch")
    use_example = example.button("Try 10 invented records", width="stretch")
    if use_own or use_example:
        memory.list, bar = None, st.empty()
        try:
            with st.spinner("The model reads the records. Another click on this page stops it."):
                memory.list = reading_list(file.getvalue() if use_own else (HERE / "examples.csv").read_bytes(), bar.progress)
        except ValueError as error:
            st.error(str(error))
        bar.empty()
    if memory.get("list") is not None:
        d = memory.list
        n = (d.decision == "read").sum()
        st.write(f"**{n} of {len(d)} records should be read, {len(d) - n} can be skipped.** Start at the top: the most promising records come first. "
                 f"A record is skipped if its score is below {CUT:.3f} and there is no warning.")
        st.dataframe(d[["place", "decision", "score", "title", "warning"]], hide_index=True,
                     column_config={"place": st.column_config.NumberColumn(width=60), "decision": st.column_config.TextColumn(width=80),
                                    "score": st.column_config.NumberColumn(format="%.3f", width=70), "title": st.column_config.TextColumn(width="large"),
                                    "warning": st.column_config.TextColumn(width="medium")})
        st.download_button("Download the list", d.to_csv(index=False, float_format="%.4f").encode("utf-8-sig"), "reading_list.csv", "text/csv", on_click="ignore")

with st.expander("How it works and where it fails"):
    st.markdown(f"""- **Model.** SPECTER2, a SciBERT trained further on citations between papers, fine-tuned on {len(PAST):,} titles and abstracts. An AI assistant had labelled them for the review.
- **Quality.** Measured against the decisions of the AI assistant, not of a person. In cross-validation the AUC is 0.939. To find 95% of the relevant records, a person reads {READ:.0%} of the list. The other 5% are missed.
- **Known errors.** About a quarter of the irrelevant records also get "Read it", because the cut-off is low: only 5% of the relevant ones may be missed. The model finds the topic well, but it often overlooks that one condition is missing. For example, it marks papers for reading that recognise stress from a wristband and not from the face, or that recognise only basic emotions.
- **Limits.** One review question, only English, full abstracts. The model reads the first 2,200 characters of an abstract. It only suggests the order. A person makes the decision.
- **Files.** An uploaded file stays in the memory of the server while the page is open. Do not upload anything confidential.""")
