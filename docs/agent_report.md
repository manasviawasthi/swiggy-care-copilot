# Care Agent Report (Part E)

All outputs below come directly from `src/tools.py`, `src/memory.py`, and `src/agent.py`, reusing `classify_ticket` / `encode_texts` (Part C), `retrieve` / `cosine_sim` (Part D), `build_prompt` / `mock_llm` / `MIN_SCORE` (Part D), `orders_clean.csv` (Part A), and `predict_one` / `RISK_THRESHOLD` / `models/model_v2.pkl` (Part B). Monetary values are in INR.

## E1: Tools (`src/tools.py`)

| Tool | Inputs | Return Keys | Error Handling |
|---|---|---|---|
| `get_order_details` | `order_id` | `order_id`, `city`, `payment_mode`, `promised_eta_min`, `actual_delivery_min`, `delay_min`, `order_value_inr`, `membership_level` | `{"error": ...}` if malformed (not `ORD` + 6 digits) or not found in `data/processed/orders_clean.csv` |
| `check_delay_compensation` | `order_id` | `delay_min`, `compensation_inr`, `policy_id` (`"P01"`) | P01 rule: `>= 60` min → INR `100`, `>= 30` min → INR `50`, else INR `0`; returns `{"error": ...}` on invalid/missing ID |
| `predict_refund_risk` | `order_id` | `risk_probability`, `is_high_risk` (`>= RISK_THRESHOLD = 0.2`) | Uses `predict_one` with `models/model_v2.pkl`; catches `ValueError` for unknown `customer_id` (D2) and returns `{"error": ...}` |
| `search_policy` | `query` | `results` (top 3 chunks with `id`, `text`, `score`) | `{"error": ...}` on empty query or retrieval failure |

## E2: Agent Loop and Decision Rule Table (`src/agent.py`)

`run_agent(message, session)` runs Perceive → Reason → Act → Observe and returns `{"answer": str, "trace": list}` where every trace entry contains `thought`, `action`, `action_input`, and `observation`. `session.recall(raw_text, k=2)` always executes **before** `session.add_user_turn(raw_text)` so the current turn can never retrieve itself. The prompt includes key facts, the capped buffer view (`MAX_CONTEXT_TOKENS = 150`), and recalled turns.

| Priority | Condition (matches `src/agent.py`) | Tool Calls | First Context Chunk & Tag | `MIN_SCORE` Applied? |
|---|---|---|---|---|
| 1 | Empty or whitespace-only message | None (0) | Polite refusal (direct) | No |
| 2 | Order ID regex `\bORD\d+\b` matched, but fails `^ORD\d{6}$` | None (0) | Polite refusal asking for `ORD` + 6 digits | No |
| 3 | No order ID, and message asks about past turns or key facts | None (0) | `[MEMORY]` (top recalled turn for recall questions, else key facts via `.get()`) | No |
| 4 | No order ID, not lateness/comp, greeting/intro (`Hi, I am ...`) | None (0) | `[CARE]` polite welcome (never `[MEMORY]`) | No |
| 5a | Valid order ID present, or remembered `last_order_id` on lateness/compensation message → `get_order_details` returns `{"error": ...}` | `get_order_details` only (1) | Polite order-not-found refusal | No |
| 5b | Valid order ID (or remembered `last_order_id` on lateness/compensation message) → order found | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` (3) | `[P01]` containing order ID, delay in minutes, INR amount, and risk flag | No |
| 6 | Any remaining policy question | `search_policy` (1) | Top retrieved policy `[P01]`–`[P12]`, or `INSUFFICIENT_CONTEXT` if `< MIN_SCORE` | Yes (`0.22`) |

## E3: Validation Behaviour (3 Refusal Cases)

| Case | Input Message | Tool Calls | Count | Agent Answer |
|---|---|---|---|---|
| Malformed order ID | `Where is ORD00026?` | `[]` | 0 | `Sorry, 'ORD00026' does not look like a valid order ID. Please check it and send 'ORD' followed by exactly 6 digits (for example ORD000266).` |
| Empty / whitespace-only | `'   '` | `[]` | 0 | `I didn't receive a message. Please share your question or order ID so I can help.` |
| Unknown valid order ID | `ORD999999 never reached me` | `['get_order_details']` | 1 | `Sorry, I could not find order ORD999999. Please double-check the order ID and try again.` |

Trace excerpt for unknown ID (`ORD999999`):

```text
[{'thought': 'Using explicit order ID (perceived category=late_delivery). Call get_order_details first regardless of ticket class.', 'action': 'get_order_details', 'action_input': {'order_id': 'ORD999999'}, 'observation': {'error': 'Order ORD999999 was not found.'}}]
```

## E4 & E5: 12-Turn Scripted Session Transcript

One `Memory` session (`MAX_CONTEXT_TOKENS = 150`, tokens approximated as whitespace-separated words). All 12 user messages are taken verbatim from `problem_statement.md`.

```text
Turn 1: USER=Hi, I am Aarav from Pune.
  ANSWER: Hi Aarav! Nice to meet you from Pune. How can I help with your Swiggy order or care policy today? [CARE]
  TOOLS: [] | BUF_VIEW_TOKENS: 27 | DROPPED_OLDER: False | TOTAL_BUF_TURNS: 2
  RECALLED(pre): []
  KEY_FACTS: {'name': 'Aarav', 'city': 'Pune'}

Turn 2: USER=My order ORD000266 was very late.
  ANSWER: Order ORD000266 was 104 minutes late (promised 30 min, actual 134 min); compensation under P01 is INR 100. Refund risk is 0.68 (high). [P01]
  TOOLS: ['get_order_details', 'check_delay_compensation', 'predict_refund_risk'] | BUF_VIEW_TOKENS: 57 | DROPPED_OLDER: False | TOTAL_BUF_TURNS: 4
  RECALLED(pre): [(1, 0.1524, 'Hi, I am Aarav from Pune.')]
  KEY_FACTS: {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}

Turn 3: USER=Will I get any compensation for it?
  ANSWER: Order ORD000266 was 104 minutes late (promised 30 min, actual 134 min); compensation under P01 is INR 100. Refund risk is 0.68 (high). [P01]
  TOOLS: ['get_order_details', 'check_delay_compensation', 'predict_refund_risk'] | BUF_VIEW_TOKENS: 88 | DROPPED_OLDER: False | TOTAL_BUF_TURNS: 6
  RECALLED(pre): [(2, 0.1132, 'My order ORD000266 was very late.'), (1, 0.0451, 'Hi, I am Aarav from Pune.')]
  KEY_FACTS: {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}

Turn 4: USER=Also what is the refund timeline for UPI?
  ANSWER: Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]
  TOOLS: ['search_policy'] | BUF_VIEW_TOKENS: 143 | DROPPED_OLDER: False | TOTAL_BUF_TURNS: 8
  RECALLED(pre): [(2, 0.2707, 'My order ORD000266 was very late.'), (3, 0.2178, 'Will I get any compensation for it?')]
  KEY_FACTS: {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}

Turn 5: USER=Can I use two promo codes next time?
  ANSWER: Promo Codes and Discounts: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]
  TOOLS: ['search_policy'] | BUF_VIEW_TOKENS: 149 | DROPPED_OLDER: True | TOTAL_BUF_TURNS: 10
  RECALLED(pre): [(2, 0.2399, 'My order ORD000266 was very late.'), (3, 0.1533, 'Will I get any compensation for it?')]
  KEY_FACTS: {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}

Turn 6: USER=How do I change my registered mobile number?
  ANSWER: Account and Mobile Number Changes: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
  TOOLS: ['search_policy'] | BUF_VIEW_TOKENS: 141 | DROPPED_OLDER: True | TOTAL_BUF_TURNS: 12
  RECALLED(pre): [(5, 0.2203, 'Can I use two promo codes next time?'), (2, 0.1347, 'My order ORD000266 was very late.')]
  KEY_FACTS: {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}

Turn 7: USER=Do Gold members get free delivery?
  ANSWER: Gold Membership Benefits: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]
  TOOLS: ['search_policy'] | BUF_VIEW_TOKENS: 127 | DROPPED_OLDER: True | TOTAL_BUF_TURNS: 14
  RECALLED(pre): [(2, 0.1921, 'My order ORD000266 was very late.'), (3, 0.1879, 'Will I get any compensation for it?')]
  KEY_FACTS: {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}

Turn 8: USER=The app freezes on the cart page.
  ANSWER: App Problems: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
  TOOLS: ['search_policy'] | BUF_VIEW_TOKENS: 131 | DROPPED_OLDER: True | TOTAL_BUF_TURNS: 16
  RECALLED(pre): [(2, 0.1882, 'My order ORD000266 was very late.'), (7, 0.1296, 'Do Gold members get free delivery?')]
  KEY_FACTS: {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}

Turn 9: USER=What is the cancellation fee after the restaurant accepts?
  ANSWER: Order Cancellation: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
  TOOLS: ['search_policy'] | BUF_VIEW_TOKENS: 138 | DROPPED_OLDER: True | TOTAL_BUF_TURNS: 18
  RECALLED(pre): [(4, 0.3241, 'Also what is the refund timeline for UPI?'), (7, 0.3065, 'Do Gold members get free delivery?')]
  KEY_FACTS: {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}

Turn 10: USER=Is Cash on Delivery allowed for a 2500 rupee order?
  ANSWER: Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
  TOOLS: ['search_policy'] | BUF_VIEW_TOKENS: 142 | DROPPED_OLDER: True | TOTAL_BUF_TURNS: 20
  RECALLED(pre): [(7, 0.42, 'Do Gold members get free delivery?'), (9, 0.2303, 'What is the cancellation fee after the restaurant accepts?')]
  KEY_FACTS: {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}

Turn 11: USER=Remind me which order I complained about and what is my name?
  ANSWER: Your name is Aarav, your city is Pune, and the order you complained about is ORD000266. [MEMORY]
  TOOLS: [] | BUF_VIEW_TOKENS: 128 | DROPPED_OLDER: True | TOTAL_BUF_TURNS: 22
  RECALLED(pre): [(2, 0.4922, 'My order ORD000266 was very late.'), (3, 0.188, 'Will I get any compensation for it?')]
  KEY_FACTS: {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}

Turn 12: USER=What did I ask earlier about changing my number?
  ANSWER: Earlier in turn 6 (similarity 0.5552), you asked: "How do I change my registered mobile number?" [MEMORY]
  TOOLS: [] | BUF_VIEW_TOKENS: 145 | DROPPED_OLDER: True | TOTAL_BUF_TURNS: 24
  RECALLED(pre): [(6, 0.5552, 'How do I change my registered mobile number?'), (11, 0.3059, 'Remind me which order I complained about and what is my name?')]
  KEY_FACTS: {'name': 'Aarav', 'city': 'Pune', 'last_order_id': 'ORD000266'}
```

### Memory Component Attribution

- **Turn 3:** Supplied by **key facts** (`last_order_id = 'ORD000266'`), even though the message contained no order ID; returned 104 minutes late and INR 100 under `[P01]`.
- **Turn 11:** Supplied by **key facts** (`name = 'Aarav'`, `city = 'Pune'`, `last_order_id = 'ORD000266'`), after older turns had already been dropped from the buffer view starting at Turn 5 (`DROPPED_OLDER: True`, buffer view = 128 tokens ≤ 150).
- **Turn 12:** Supplied by **vector memory** recall of **Turn 6** (`"How do I change my registered mobile number?"`, cosine similarity **`0.5552`**), run before storing Turn 12 so it did not retrieve itself.
- All scripted policy turns (Turns 4–10) scored above `MIN_SCORE = 0.22` and cited the correct policy (`P02`, `P08`, `P09`, `P11`, `P10`, `P07`, `P06`).

## E6: Eight Single-Message Scenarios (Fresh Session Each)

| # | Message | Tools Called | Delay (min) | Compensation | Policy / Result | Matches Expected? |
|---|---|---|---|---|---|---|
| 1 | `ORD000266 was delivered so late, what do I get?` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 104 | INR 100 | `[P01]`, risk 0.68 (high) | Yes |
| 2 | `Order ORD000047 arrived late` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 58 | INR 50 | `[P01]`, risk 0.49 (high) | Yes |
| 3 | `ORD000009 reached after a long wait` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 30 | INR 50 | `[P01]`, risk 0.30 (high) | Yes |
| 4 | `ORD000001 was a bit late` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 29 | INR 0 | `[P01]`, risk 0.17 (low) | Yes |
| 5 | `ORD000002 was fine, just checking the status` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 8 | INR 0 | `[P01]`, risk 0.08 (low) | Yes |
| 6 | `ORD999999 never reached me` | `get_order_details` (only) | — | — | Not-found error, polite refusal | Yes |
| 7 | `Where is ORD00026?` | None | — | — | Malformed ID rejected politely | Yes |
| 8 | `How long does a card refund take?` | `search_policy` | — | — | `[P02]` (top score `0.7222`) | Yes |

## E7: Single Agent vs Several Agents

A single agent is the right design for Swiggy Care Copilot because the toolset is small (four fast local Python functions), routing rules are deterministic and easy to inspect in one place, and there is no real LLM latency or context conflict across tools. Keeping one loop avoids unnecessary orchestration overhead, simplifies tracing (`thought`, `action`, `action_input`, `observation`), and shares one `Memory` instance cleanly per session. Splitting into multiple agents would make sense only if the system grew to include live payment reversals, restaurant outreach, fraud escalation, or separate compliance reviews with different permissions and SLAs. In that multi-agent setup, a **Triage Agent** would classify intent and validate IDs, handing structured context to an **Order Operations Agent** (order lookups, P01 credits, refund-risk scoring) or a **Policy Specialist Agent** (RAG retrieval with citations). A **Supervisor / Escalation Agent** would receive the combined result, check high-risk or low-confidence flags, enforce policy guardrails, and either send the final reply or route the ticket to a human care executive.
