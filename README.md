# The Signal Desk: News Headline Section Classifier

Classifies a news headline into one of 4 sections: **business, sports, tech, world**.
Built for the Epoch Zero NLP (Advanced) capstone.

- **Live demo:** https://nlpcapstone-eipgqlwx8cqecextp6l68a.streamlit.app/
- **Model on Hugging Face Hub:** https://huggingface.co/nisarga166/signal-desk-distilbert
- **Notebook:** `NLP_CapstoneProject_Nisarga (1).ipynb`

---

## 1. Data

### Collection
Headlines were collected from public RSS feeds with Python `feedparser`. The label is the section of the feed the headline came from. No personal data was collected.

| Section | Sources (RSS feeds) |
|---|---|
| Tech | The Hindu (Internet, Gadgets), The Guardian (AI, Games, Data & Security), NYT (Personal Tech), Wired (Gear, Security, Business), Ars Technica (Gadgets, Technology Lab, Gaming) |
| World | BBC News (Middle East, Latin America, US & Canada, Australia, India, China), The Guardian (Asia, Europe, Middle East, Africa, Americas), NYT (Asia Pacific, Europe, Middle East, Africa, Americas) |
| Business | The Guardian (Economics, Stock Markets, Retail), NYT (Economy, Your Money, DealBook), The Hindu (Agri-Business) |
| Sports | BBC Sport (Tennis, Formula 1, Rugby Union), The Hindu (Hockey, Athletics) |

- Collected on **30 Nov 2026**: **2,013** headlines after removing duplicate titles (`news_raw.csv`).
- RSS feeds only show their latest items, so re-running the collection cell on another day returns a different set. All results use the saved original `news_raw.csv`.

### Cleaning
Each headline was lowercased. URLs, emails, mentions, numbers and symbols were removed. NLTK stopwords were removed (keeping "not" and "no") and words were lemmatized. Rows that became empty and duplicates after cleaning were dropped, leaving **2,010** headlines.

### Class distribution

| Section | Headlines |
|---|---|
| sports | 621 |
| tech | 482 |
| business | 454 |
| world | 453 |
| **Total** | **2,010** |

### Split
Shuffled with `random.seed(42)` and split **70 / 15 / 15**: train 1,407, validation 301, test 302. All three models use exactly the same split, saved in `splits.pkl`.

---

## 2. Models

| Model | What it is |
|---|---|
| **A: Classical** | Word-embedding bag-of-words classifier: averaged word embeddings (dim 16), then a small MLP (hidden 16, ReLU, dropout 0.5). Adam (lr 0.001, weight decay 1e-4), batch 32, early stopping on validation loss. Vocabulary built from training text only. |
| **B: RNN** | LSTM (PyTorch): embedding (dim 64), then LSTM (hidden 64) with packed sequences so padding is ignored, dropout 0.5, linear output. Adam (lr 0.001, weight decay 1e-4), early stopping. |
| **C: Transformer** | `distilbert-base-uncased` fine-tuned with Hugging Face `Trainer`: max length 32, lr 2e-5, batch 32, 4 epochs, weight decay 0.01, best epoch kept by validation macro-F1. |

---

## 3. Results (macro-F1)

| Model | Original test (302) | Shifted test (409) | Drop |
|---|---|---|---|
| A: Classical | 0.689 | 0.560 | -0.129 |
| B: LSTM | 0.543 | 0.451 | -0.092 |
| **C: DistilBERT** | **0.808** | **0.720** | **-0.088** |

Model C is the best model on both test sets.

---

## 4. Stress test

**Shift set:** headlines from different news sites that were **not used in training**: Times of India, Sky News, Hindustan Times, CNBC, Economic Times and Livemint (`news_shift.csv`). 415 headlines were collected. After the same cleaning, and after removing any headline already in the training data, **409** remained: business 164, tech 144, sports 58, world 43.

All three models dropped on the shifted set. **Model A dropped the most (-0.129)**, because it only averages word embeddings learned from about 1,400 headlines: Indian business and tech sites use many words it never saw, which become "unknown" and leave it little to go on. Model B dropped less but was already the weakest model. **Model C dropped the least (-0.088)**: DistilBERT was pre-trained on a large amount of general English, so it still understands new words and writing styles from sources it was never fine-tuned on. The shift set is also imbalanced (mostly business and tech, which overlap a lot), which makes it harder than the original test set.

---

## 5. Error analysis (Model C, 10 wrong test examples)

Model C got **55 of 302** test headlines wrong. Headlines are shown after cleaning, which is the text the model saw.

| # | Headline (cleaned) | True | Predicted (confidence) | Reason |
|---|---|---|---|---|
| 1 | shareholder sue intel ceo cfo stock drop percent one day | tech | business (0.67) | The headline fits two sections. Every word ("shareholder", "sue", "CFO", "stock") is a business word, so the model is arguably right and the label is debatable. |
| 2 | tamil nadus smat campaign expose reluctance move beyond familiar personnel approach | sports | business (0.51) | The model does not know that SMAT means the Syed Mushtaq Ali Trophy (cricket), and words like "campaign" and "personnel" sound like business. |
| 3 | almost impossible escape amazon million customer ensnared | business | tech (0.82) | "Amazon" appears mostly in tech headlines in the training data, so the company name pulled it towards tech. |
| 4 | halo formula | sports | tech (0.39) | Only 2 words are left after cleaning. The original headline probably had context that stopword removal and lemmatization took out. DistilBERT was trained on natural sentences, so stopword-stripped text may have cost accuracy. |
| 5 | northeast india get first astro tourism observatory arunchal pradesh | tech | world (0.41) | It is unclear if an astro-tourism observatory is tech, science or travel. The label is debatable, and 0.41 shows the model was torn between classes. "India" pulled it towards world. |
| 6 | bargain hunting hiding post family addicted vinted | tech | business (0.76) | The label is debatable. "Bargain" and "Vinted" fit business, so it labelled it business with 0.76 confidence. |
| 7 | graduate managing ai learning much else | business | tech (0.85) | In the training data, most headlines containing "AI" came from tech, so the model learned the shortcut "AI means tech", even when the story is about jobs or education. |
| 8 | analysis trump new tariff less threat | world | business (0.84) | It picked up "tariff", a typical business word, and labelled it business with 0.84 confidence. More varied data would fix this. |
| 9 | quieton noise cancellation bud work well india loud surroundings one big gripe | tech | business (0.55) | The 0.55 confidence shows the model was torn. "QuietOn" is a brand name that lowercasing turned into an unknown word, so the clue was lost. |
| 10 | pizza history ai agent cardless purchase first uk | business | tech (0.87) | The same "AI means tech" shortcut as #7: "AI agent" outweighed "purchase" and "cardless", which point to business. |

**Main patterns:** keyword shortcuts ("AI", "Amazon", "tariff"), labels that genuinely fit two sections, and information lost during cleaning (very short headlines, brand names). Fixes: more varied training data, and feeding DistilBERT the original headline instead of the stopword-stripped one.

---

## 6. Live demo

The best model (C) is on the Hugging Face Hub: https://huggingface.co/nisarga166/signal-desk-distilbert

The demo app (`app.py`) loads the model from the Hub and shows the **top 3 sections with confidence** for any headline typed in.

**Note:** the demo runs on **Streamlit Community Cloud** instead of a Gradio Space, as suggested by the instructor, because creating a Gradio Space required a paid plan.

---

## 7. How to run

**Demo app (locally):**
```
pip install -r requirements.txt
streamlit run app.py
```

**Notebook:** open `NLP_CapstoneProject_Nisarga (1).ipynb` in Google Colab, upload `news_raw.csv` and `news_shift.csv` from this repo, and run the cells in order. Skip the Google Drive cells, which were only used to save files between Colab sessions.

## Files

| File | What it is |
|---|---|
| `NLP_CapstoneProject_Nisarga (1).ipynb` | Full notebook: collection, cleaning, split, Models A/B/C, stress test, error analysis |
| `news_raw.csv` | Main dataset (2,013 headlines, collected 30 Nov 2026) |
| `news_shift.csv` | Stress-test set (415 headlines from different news sites) |
| `app.py` | Streamlit demo |
| `requirements.txt` | Packages for the demo |
