# Ticket Text Classification Report (Part C)

All numbers below come directly from `src/text.py` run on `data/raw/tickets.csv` (900 tickets, 6 categories, `random_state=42`, `torch.manual_seed(42)`).

## C1: Text Cleaning and Preprocessing (`src/text.py`)

`clean_text(s)` runs in this exact order: lowercase → remove URLs → remove mentions (`@user`) → remove order references (`order #ORD000123`, `#ORD000123`, `ORD000123`) **before** hashtags → remove hashtags (`#tag`) → remove punctuation and digits → tokenise into a list of words (Decision D4).

Validation across all 900 tickets:

```text
bad_url=0 bad_men=0 bad_hash=0 bad_ord=0 bad_punct=0 bad_dig=0
```

### Five Original vs Cleaned Tickets

| Ticket ID | Category | Original Text | `clean_text(s)` Output | `preprocess(s)` Output |
|---|---|---|---|---|
| `T0261` | `wrong_or_missing_item` | `incomplete order delivered, the raita is absent https://help.example.com/t/6474` | `['incomplete', 'order', 'delivered', 'the', 'raita', 'is', 'absent']` | `['incomplet', 'order', 'deliv', 'raita', 'absent']` |
| `T0471` | `refund_status` | `cancelled my order last week and the money has not returned, please help https://help.example.com/t/5162` | `['cancelled', 'my', 'order', 'last', 'week', 'and', 'the', 'money', 'has', 'not', 'returned', 'please', 'help']` | `['cancel', 'order', 'week', 'money', 'return', 'help']` |
| `T0542` | `refund_status` | `how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456` | `['how', 'many', 'more', 'days', 'will', 'the', 'refund', 'take', 'to', 'reflect', 'also', 'why', 'is', 'my', 'dinner', 'so', 'delayed', 'please', 'help']` | `['day', 'refund', 'reflect', 'dinner', 'delay', 'help']` |
| `T0814` | `app_or_account` | `kyc verification is stuck and I cannot continue @support #worstservice` | `['kyc', 'verification', 'is', 'stuck', 'and', 'i', 'cannot', 'continue']` | `['kyc', 'verif', 'stuck', 'continu']` |
| `T0137` | `late_delivery` | `MY ORDER IS VERY LATE, IT WAS SUPPOSED TO ARRIVE 49 MINUTES AGO, VERY DISAPPOINTED order #ORD003975` | `['my', 'order', 'is', 'very', 'late', 'it', 'was', 'supposed', 'to', 'arrive', 'minutes', 'ago', 'very', 'disappointed']` | `['order', 'late', 'suppos', 'arriv', 'minut', 'ago', 'disappoint']` |

### Stemming vs Lemmatisation

Chosen technique: **`PorterStemmer`** (`nltk.stem`) combined with **`sklearn.feature_extraction.text.ENGLISH_STOP_WORDS`**. Neither requires downloading separate NLTK corpora, so a fresh clone runs fully offline apart from the sentence-embedding model. For a care-routing task, stemming is fast, deterministic, and collapses noun/verb variants (such as `cancellation` and `cancelled` both becoming `cancel`) so rare wording variations share one feature without needing POS tags.

Three corpus words where stemming and lemmatisation differ:

| Corpus Word | `PorterStemmer` Result | Typical Lemma | Difference |
|---|---|---|---|
| `cancellation` | `cancel` | `cancellation` | Stemming merges the noun with `cancelled`; lemmatisation keeps them separate. |
| `verification` | `verif` | `verification` | Stemming truncates the suffix to a non-dictionary stem; lemmatisation preserves the full word. |
| `vegetables` | `veget` | `vegetable` | Stemming strips `-ables` aggressively; lemmatisation restores the singular dictionary form. |

## C2: Bag of Words, TF-IDF, and Manual Calculation

Computed over the 900 preprocessed tickets:

| Matrix | Vocabulary Size | Shape | Non-Zero Cells | Zero Cells (%) |
|---|---|---|---|---|
| Bag of Words (`CountVectorizer`) | 170 | `(900, 170)` | 5,928 | 96.13% |
| TF-IDF (`TfidfVectorizer`) | 170 | `(900, 170)` | 5,928 | 96.13% |

### Manual TF-IDF Step-by-Step (`tfidf_manual`)

Formulas (Decision D5, natural log, no smoothing, no L2 normalisation):

- `tf(t, d) = count(t in d) / total_terms(d)`
- `idf(t) = ln(N / df(t))`
- `tfidf_manual(t, d) = tf(t, d) * idf(t)`

Selected ticket: **`T0545`** (`doc_index = 0`, category `refund_status`, 5 distinct preprocessed terms):

- Original: `I was promised a refund but nothing has come back to my account, very disappointed!!!`
- Preprocessed: `['promis', 'refund', 'come', 'account', 'disappoint']`
- Term: `refund`

Step-by-step arithmetic:

1. `count('refund' in doc) = 1`
2. `total_terms(doc) = 5`
3. `tf = 1 / 5 = 0.200000`
4. `N = 900` documents; `df('refund') = 129` documents containing `'refund'`
5. `N / df = 900 / 129 = 6.976744`
6. `idf = ln(6.976744) = 1.942582`
7. `tf * idf = 0.200000 * 1.942582 = 0.388516`
8. `tfidf_manual(all_prep, 0, 'refund') = 0.388516` (exact match to 6 decimal places)

(This intentionally differs from scikit-learn's `TfidfVectorizer`, which adds `+1` smoothing and L2 row normalisation.)

Five highest-scoring terms in `T0545` under `tfidf_manual`:

| Rank | Term | `tfidf_manual` Score |
|---|---|---|
| 1 | `come` | 0.716704 |
| 2 | `promis` | 0.562682 |
| 3 | `account` | 0.522548 |
| 4 | `disappoint` | 0.507943 |
| 5 | `refund` | 0.388516 |

## C3: Class Balance

| Category | Ticket Count |
|---|---|
| `app_or_account` | 150 |
| `food_quality` | 150 |
| `late_delivery` | 150 |
| `payment_failure` | 150 |
| `refund_status` | 150 |
| `wrong_or_missing_item` | 150 |
| **Total** | **900** |

## C4: Classifier 1 — TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`)

Stratified 80/20 split (`random_state=42`): 720 train tickets, 180 test tickets (30 per class). One `Pipeline` fits `TfidfVectorizer(preprocessor=src.text.preprocess_to_string)` strictly on training tickets, followed by `LogisticRegression(max_iter=2000, random_state=42)`. Custom preprocessing lives in `src/text.py` (not `__main__`), so the saved pipeline reloads cleanly as `src.text`.

- **Train macro-F1:** `0.9680`
- **Test macro-F1:** `0.9500` (exceeds the 0.85 requirement)

### Per-Class Test Metrics

| Category | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `app_or_account` | 0.9032 | 0.9333 | 0.9180 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 0.9355 | 0.9667 | 0.9508 | 30 |
| `payment_failure` | 0.9375 | 1.0000 | 0.9677 | 30 |
| `refund_status` | 1.0000 | 0.9000 | 0.9474 | 30 |
| `wrong_or_missing_item` | 0.9355 | 0.9667 | 0.9508 | 30 |
| **Macro Avg** | **0.9519** | **0.9500** | **0.9500** | **180** |

### 6 × 6 Confusion Matrix (Rows = True, Cols = Predicted)

| True \ Pred | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` | Row Sum |
|---|---|---|---|---|---|---|---|
| `app_or_account` | 28 | 0 | 1 | 1 | 0 | 0 | 30 |
| `food_quality` | 1 | 28 | 0 | 0 | 0 | 1 | 30 |
| `late_delivery` | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| `refund_status` | 1 | 0 | 0 | 1 | 27 | 1 | 30 |
| `wrong_or_missing_item` | 0 | 0 | 1 | 0 | 0 | 29 | 30 |

## C5: Classifier 2 — Sentence Embeddings + PyTorch MLP (`models/ticket_mlp_v1.pt`)

Lightly cleaned, unstemmed tickets encoded with `all-MiniLM-L6-v2` (asserted 384 columns: train `(720, 384)`, test `(180, 384)`). Same stratified 80/20 split, `torch.manual_seed(42)`.

- **Architecture:** `nn.Linear(384, 128)` → `nn.ReLU()` → `nn.Dropout(0.3)` → `nn.Linear(128, 6)` (raw logits, no softmax before loss).
- **Loss & optimiser:** `nn.CrossEntropyLoss()` with integer class labels; `Adam(lr=0.001, weight_decay=0.0001)`.
- **Regularisation:** `Dropout(0.3)` randomly zeroes hidden activations during training to stop the MLP memorising template-specific embedding dimensions, and `weight_decay=0.0001` (L2 penalty) shrinks large weights on this small 720-row training set.
- **Training loop:** 120 epochs, strict five-step order each epoch (`zero_grad()`, forward pass, loss, `backward()`, `step()`). Evaluated with `model.eval()` and `torch.no_grad()`.

### Training Loss (Every 10 Epochs)

| Epoch | Training Loss |
|---|---|
| 10 | 1.6905 |
| 20 | 1.5210 |
| 30 | 1.2964 |
| 40 | 1.0421 |
| 50 | 0.7847 |
| 60 | 0.5766 |
| 70 | 0.4187 |
| 80 | 0.3254 |
| 90 | 0.2554 |
| 100 | 0.2089 |
| 110 | 0.1819 |
| 120 | 0.1566 |

### Train and Test Macro-F1 and Per-Class Metrics

- **Train macro-F1:** `0.9750` (accuracy `0.9750` on 720 tickets)
- **Test macro-F1:** `0.9833` (accuracy `0.9833` on 180 tickets)

| Category | Train F1 (120) | Test Precision | Test Recall | Test F1 (30) |
|---|---|---|---|---|
| `app_or_account` | 0.9754 | 0.9375 | 1.0000 | 0.9677 |
| `food_quality` | 0.9832 | 1.0000 | 0.9333 | 0.9655 |
| `late_delivery` | 0.9750 | 1.0000 | 0.9667 | 0.9831 |
| `payment_failure` | 0.9833 | 1.0000 | 1.0000 | 1.0000 |
| `refund_status` | 0.9664 | 0.9677 | 1.0000 | 0.9836 |
| `wrong_or_missing_item` | 0.9667 | 1.0000 | 1.0000 | 1.0000 |
| **Macro Avg** | **0.9750** | **0.9842** | **0.9833** | **0.9833** |

### 6 × 6 Confusion Matrix (Rows = True, Cols = Predicted)

| True \ Pred | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` | Row Sum |
|---|---|---|---|---|---|---|---|
| `app_or_account` | 30 | 0 | 0 | 0 | 0 | 0 | 30 |
| `food_quality` | 1 | 28 | 0 | 0 | 1 | 0 | 30 |
| `late_delivery` | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| `refund_status` | 0 | 0 | 0 | 0 | 30 | 0 | 30 |
| `wrong_or_missing_item` | 0 | 0 | 0 | 0 | 0 | 30 | 30 |

**Loss and overfitting note (2 sentences):** Training loss drops smoothly and monotonically from `1.6905` at epoch 10 to `0.1566` at epoch 120 without plateauing or rebounding, showing stable convergence. Test macro-F1 (`0.9833`) is slightly higher than train macro-F1 (`0.9750`), indicating no overfitting on this split (aided by dropout and weight decay, though the synthetic train and test sets also share base templates).

## C6: Classifier Comparison, Error Analysis, and Routing Choice

### Comparison Table

| Category | TF-IDF + LR F1 | MiniLM + PyTorch MLP F1 |
|---|---|---|
| `app_or_account` | 0.9180 | 0.9677 |
| `food_quality` | 0.9655 | 0.9655 |
| `late_delivery` | 0.9508 | 0.9831 |
| `payment_failure` | 0.9677 | 1.0000 |
| `refund_status` | 0.9474 | 0.9836 |
| `wrong_or_missing_item` | 0.9508 | 1.0000 |
| **Macro-F1** | **0.9500** | **0.9833** |

### Error Analysis (6 Distinct Wrong Test Tickets)

Starting with all 3 errors from the better classifier (MiniLM + PyTorch MLP), followed by 3 distinct errors from TF-IDF + Logistic Regression (skipping TF-IDF `#121` because it is the same ticket as MLP `#121`):

| # | Classifier | Test Idx | True Category | Predicted Category | Ticket Text | Likely Cause |
|---|---|---|---|---|---|---|
| 1 | MiniLM + MLP | 18 | `food_quality` | `app_or_account` | `food quality was terrible, soggy and undercooked, also unable to update my delivery address in the application, kindly resolve` | Second distracting complaint (`unable to update my delivery address in the application`) outweighs the food-quality clause in the pooled sentence embedding. |
| 2 | MiniLM + MLP | 119 | `food_quality` | `refund_status` | `The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!` | Second distracting complaint explicitly mentions refund and account (`promised a refund`), pulling the semantic vector toward `refund_status`. |
| 3 | MiniLM + MLP | 121 | `late_delivery` | `app_or_account` | `the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank` | Second distracting complaint (`promo code field does not load and the screen goes blank`) contains longer, more distinctive UI phrasing than the delivery clause; both models failed on this ticket. |
| 4 | TF-IDF + LR | 43 | `refund_status` | `wrong_or_missing_item` | `Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!` | Second distracting complaint supplies rare high-IDF tokens (`pack`, `wrong`, `item`, `forgot`, `extra`) that outweigh the weaker refund-status terms (`cancel`, `money`, `return`). |
| 5 | TF-IDF + LR | 84 | `refund_status` | `payment_failure` | `refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks` | Second distracting complaint adds strong payment-failure vocabulary (`transact`, `declin`, `error`, `balanc`, `reduc`) plus overlapping `bank` wording. |
| 6 | TF-IDF + LR | 102 | `refund_status` | `app_or_account` | `cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice` | Second distracting complaint contributes high-weight tokens (`app`, `crash`, `open`, `cart`) that dominate the bag-of-words score over the earlier refund clause. |

### Chosen Routing Classifier

`classify_ticket(text)` in `src/text.py` uses **MiniLM + PyTorch MLP** (`models/ticket_mlp_v1.pt` + `all-MiniLM-L6-v2`), returning `(category, confidence)` where `confidence` is the softmax probability. It achieves higher test macro-F1 (`0.9833` vs `0.9500`), matches or beats TF-IDF on every single class, makes only 3 errors vs 9, and better handles paraphrased customer messages outside the training vocabulary. **Limitation:** Selecting the routing classifier by comparing test macro-F1 is a decision made on the test set (explicitly permitted by the brief) rather than on a separate validation split.
