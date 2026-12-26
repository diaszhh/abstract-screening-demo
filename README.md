# Reading list for a systematic review

A systematic review asks how accurately models recognise stress or burnout from the face. The search finds many more papers than fit. This demo puts titles with abstracts in order, so that a person reads the promising ones first.

**Model.** [SPECTER2](https://huggingface.co/allenai/specter2_base) ([Apache 2.0](LICENSE.txt), [source](https://github.com/allenai/SPECTER2)), a SciBERT trained further on citations between papers, fine-tuned on 1,194 titles and abstracts from PubMed and OpenAlex. An AI assistant had labelled them for the review. The weights are saved in half precision, which changes the score by less than 0.001.

**Quality.** Measured against the decisions of the AI assistant, not of a person. In 5-fold cross-validation the AUC is 0.939. To find 95% of the relevant records, a person reads 54% of the list. The other 5% are missed.

**Limits.** One review question, only English, full abstracts. The model often overlooks that one condition of the review is missing, for example when stress is recognised from a wristband and not from the face. It only suggests the order. A person makes the decision.

**Files.** `app.py` is the page, `screener.py` the model and the reading list, `model/` the weights, `scores.csv` the validation scores without titles, `examples.csv` ten invented records.

**Run it on a computer:** `pip install -r requirements.txt`, then `streamlit run app.py`.

Course project, Narxoz University, 2026.
