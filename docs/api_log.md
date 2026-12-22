# API Request Log and Batch vs Real-Time Report (Part F)

All JSON payloads, HTTP status codes, and timings below were captured from real HTTP calls against a local `uvicorn` server on `127.0.0.1:8000` measured with `time.perf_counter()` around each request. The server was stopped cleanly after logging.

## Server Start Command

```text
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Models (`models/model_v2.pkl`, `models/ticket_mlp_v1.pt`), `data/processed/customer_segments.csv`, and `all-MiniLM-L6-v2` are loaded once at startup inside FastAPI's `lifespan` handler. The first `GET /health` call (`521.88 ms`) includes initial client connection and server warm-up.

## F2: Real HTTP Request and Response Log

### `GET /health` — Status `200` (`521.88 ms`, includes warm-up)

Response JSON:

```json
{"status": "ok", "model_version": "v2"}
```

### `POST /predict-risk` (4 logged calls)

#### 1. Valid high-risk order (`ORD000266`) — Status `200` (`37.14 ms`)

Request JSON:

```json
{"order_id": "ORD000266", "customer_id": "C0861", "order_date": "2026-05-08", "order_hour": 22, "city": "Bengaluru", "city_tier": "Metro", "cuisine_category": "North Indian", "membership_level": "Gold", "payment_mode": "UPI", "weather": "Clear", "items_count": 2, "order_value_inr": 406, "delivery_distance_km": 2.5, "promised_eta_min": 30, "actual_delivery_min": 134, "restaurant_rating": 3.7, "customer_age": 35.0, "customer_tenure_days": 899, "orders_last_90d": 15, "avg_order_value_inr": 338, "is_high_value_order": false}
```

Response JSON:

```json
{"risk_probability": 0.6848812103271484, "risk_threshold": 0.2, "is_high_risk": true}
```

#### 2. Valid low-risk order (`ORD000002`) — Status `200` (`24.58 ms`)

Request JSON:

```json
{"order_id": "ORD000002", "customer_id": "C0973", "order_date": "2026-06-02", "order_hour": 16, "city": "Hyderabad", "city_tier": "Metro", "cuisine_category": "Fast Food", "membership_level": "Silver", "payment_mode": "UPI", "weather": "Rain", "items_count": 6, "order_value_inr": 688, "delivery_distance_km": 3.5, "promised_eta_min": 29, "actual_delivery_min": 37, "restaurant_rating": 3.2, "customer_age": 26.0, "customer_tenure_days": 347, "orders_last_90d": 8, "avg_order_value_inr": 811, "is_high_value_order": false}
```

Response JSON:

```json
{"risk_probability": 0.0845714807510376, "risk_threshold": 0.2, "is_high_risk": false}
```

#### 3. Invalid request (missing required field `city`) — Status `422` (`2.39 ms`)

Request JSON:

```json
{"order_id": "ORD000266", "customer_id": "C0861", "order_date": "2026-05-08", "order_hour": 22, "city_tier": "Metro", "cuisine_category": "North Indian", "membership_level": "Gold", "payment_mode": "UPI", "weather": "Clear", "items_count": 2, "order_value_inr": 406, "delivery_distance_km": 2.5, "promised_eta_min": 30, "actual_delivery_min": 134, "restaurant_rating": 3.7, "customer_age": 35.0, "customer_tenure_days": 899, "orders_last_90d": 15, "avg_order_value_inr": 338, "is_high_value_order": false}
```

Response JSON:

```json
{"detail": [{"type": "missing", "loc": ["body", "city"], "msg": "Field required", "input": {"order_id": "ORD000266", "customer_id": "C0861", "order_date": "2026-05-08", "order_hour": 22, "city_tier": "Metro", "cuisine_category": "North Indian", "membership_level": "Gold", "payment_mode": "UPI", "weather": "Clear", "items_count": 2, "order_value_inr": 406, "delivery_distance_km": 2.5, "promised_eta_min": 30, "actual_delivery_min": 134, "restaurant_rating": 3.7, "customer_age": 35.0, "customer_tenure_days": 899, "orders_last_90d": 15, "avg_order_value_inr": 338, "is_high_value_order": false}}]}
```

#### 4. Invalid request (unknown `customer_id`, Decision D2) — Status `400` (`19.37 ms`)

Request JSON:

```json
{"order_id": "ORD000266", "customer_id": "C99999", "order_date": "2026-05-08", "order_hour": 22, "city": "Bengaluru", "city_tier": "Metro", "cuisine_category": "North Indian", "membership_level": "Gold", "payment_mode": "UPI", "weather": "Clear", "items_count": 2, "order_value_inr": 406, "delivery_distance_km": 2.5, "promised_eta_min": 30, "actual_delivery_min": 134, "restaurant_rating": 3.7, "customer_age": 35.0, "customer_tenure_days": 899, "orders_last_90d": 15, "avg_order_value_inr": 338, "is_high_value_order": false}
```

Response JSON:

```json
{"detail": "Unknown customer_id not found in customer_segments.csv: C99999"}
```

### `POST /triage` (3 logged calls)

#### 1. Valid late-delivery ticket — Status `200` (`25.26 ms`)

Request JSON:

```json
{"text": "my order has not arrived and it is late"}
```

Response JSON:

```json
{"category": "late_delivery", "confidence": 0.8449516892433167}
```

#### 2. Valid payment-failure ticket — Status `200` (`20.3 ms`)

Request JSON:

```json
{"text": "money got debited from my UPI but order failed"}
```

Response JSON:

```json
{"category": "payment_failure", "confidence": 0.9272232055664062}
```

#### 3. Invalid request (whitespace-only text) — Status `422` (`2.59 ms`)

Request JSON:

```json
{"text": "   "}
```

Response JSON:

```json
{"detail": [{"type": "value_error", "loc": ["body", "text"], "msg": "Value error, Ticket text must not be empty or whitespace-only.", "input": "   ", "ctx": {"error": {}}}]}
```

### `POST /ask` (4 logged calls)

#### 1. Valid order-delay query (`session_id = "demo-s1"`) — Status `200` (`156.7 ms`)

Request JSON:

```json
{"message": "My order ORD000266 was very late.", "session_id": "demo-s1"}
```

Response JSON:

```json
{"answer": "Order ORD000266 was 104 minutes late (promised 30 min, actual 134 min); compensation under P01 is INR 100. Refund risk is 0.68 (high). [P01]", "trace": [{"thought": "Using explicit order ID (perceived category=late_delivery). Call get_order_details first regardless of ticket class.", "action": "get_order_details", "action_input": {"order_id": "ORD000266"}, "observation": {"order_id": "ORD000266", "city": "Bengaluru", "payment_mode": "UPI", "promised_eta_min": 30, "actual_delivery_min": 134, "delay_min": 104, "order_value_inr": 406, "membership_level": "Gold"}}, {"thought": "Order ORD000266 found. Check delay compensation under policy P01.", "action": "check_delay_compensation", "action_input": {"order_id": "ORD000266"}, "observation": {"delay_min": 104, "compensation_inr": 100, "policy_id": "P01"}}, {"thought": "Estimate refund risk for order ORD000266 using model_v2.", "action": "predict_refund_risk", "action_input": {"order_id": "ORD000266"}, "observation": {"risk_probability": 0.6848812103271484, "is_high_risk": true}}]}
```

#### 2. Valid follow-up using remembered order (`session_id = "demo-s1"`) — Status `200` (`160.63 ms`)

Request JSON:

```json
{"message": "Will I get any compensation for it?", "session_id": "demo-s1"}
```

Response JSON:

```json
{"answer": "Order ORD000266 was 104 minutes late (promised 30 min, actual 134 min); compensation under P01 is INR 100. Refund risk is 0.68 (high). [P01]", "trace": [{"thought": "Using remembered last_order_id ORD000266 (perceived category=refund_status). Call get_order_details first regardless of ticket class.", "action": "get_order_details", "action_input": {"order_id": "ORD000266"}, "observation": {"order_id": "ORD000266", "city": "Bengaluru", "payment_mode": "UPI", "promised_eta_min": 30, "actual_delivery_min": 134, "delay_min": 104, "order_value_inr": 406, "membership_level": "Gold"}}, {"thought": "Order ORD000266 found. Check delay compensation under policy P01.", "action": "check_delay_compensation", "action_input": {"order_id": "ORD000266"}, "observation": {"delay_min": 104, "compensation_inr": 100, "policy_id": "P01"}}, {"thought": "Estimate refund risk for order ORD000266 using model_v2.", "action": "predict_refund_risk", "action_input": {"order_id": "ORD000266"}, "observation": {"risk_probability": 0.6848812103271484, "is_high_risk": true}}]}
```

#### 3. Valid policy question (`session_id = "demo-s2"`) — Status `200` (`51.67 ms`)

Request JSON:

```json
{"message": "How long does a card refund take?", "session_id": "demo-s2"}
```

Response JSON:

```json
{"answer": "Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]", "trace": [{"thought": "No order ID applies (category=refund_status). Search the care policy handbook with search_policy.", "action": "search_policy", "action_input": {"query": "How long does a card refund take?"}, "observation": {"results": [{"id": "P02", "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.", "score": 0.7221833702481465}, {"id": "P01", "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.", "score": 0.3789563768347594}, {"id": "P05", "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.", "score": 0.37238784627830895}]}}]}
```

#### 4. Invalid request (empty / whitespace-only message) — Status `422` (`1.38 ms`)

Request JSON:

```json
{"message": "   ", "session_id": "demo-s3"}
```

Response JSON:

```json
{"detail": [{"type": "value_error", "loc": ["body", "message"], "msg": "Value error, message must not be empty or whitespace-only.", "input": "   ", "ctx": {"error": {}}}]}
```

## F3: Batch vs Real-Time Prediction (`src/predict.py`)

Both `predict_one` and `predict_batch` take cleaned orders (without `refund_requested`) and share `build_features` and `prepare_model_matrix` with fixed categories. `predict_batch` writes `order_id`, `customer_id`, `risk_probability`, and `is_high_risk` to `output_csv` and returns the DataFrame in memory.

### 20-Order Parity Check

```text
PARITY_20_IN_MEM: 0.000e+00 (<=1e-9: True)
PARITY_20_CSV:    8.327e-17 (<=1e-6: True)
```

### Timing Benchmark (Warm `model_v2` and Segment Map)

| Mode | Workload | Total Time (ms) | Per-Order Time (ms) | Notes |
|---|---|---|---|---|
| Real-time (`predict_one`) | 100 sequential single-order calls | 2,291.48 | 22.9148 | Average after 1 warm-up call |
| Batch (`predict_batch`) | 1 CSV run over all 4,000 orders | 83.50 | 0.0209 | 500 orders flagged high-risk (`>= 0.2`) |

### Which Care Use Cases Should Use Each Mode

Use **batch mode** (`predict_batch`) for scheduled jobs such as nightly proactive-outreach lists, daily ops dashboards, and fairness audits over thousands of orders, because vectorised feature building and XGBoost scoring run roughly 1,096 times faster per order (`0.0209 ms` vs `22.9148 ms`). Use **real-time mode** (`predict_one` via `/predict-risk` or `/ask`) for live customer chat turns, immediate ticket triage, and single-order escalation checks where an agent needs one fresh answer in ~23 ms without waiting for a batch window. Both modes stay strictly aligned to `0.000e+00` in memory because they share `build_features`.
