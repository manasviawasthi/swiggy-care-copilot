# EDA Findings

Computed on the 4,000 unique orders (`read_orders("data/raw/orders.csv").drop_duplicates()`), so the 80 exact duplicate rows do not distort counts, fences, correlations, or refund rates. All values are in INR where monetary.

## (a) Five-Number Summary and Skewness

| Column | Min | Q1 | Median | Q3 | Max | Mean | Skewness |
|---|---|---|---|---|---|---|---|
| `order_value_inr` | 95.00 | 245.00 | 311.00 | 429.00 | 8874.00 | 396.19 | 12.5939 |
| `delivery_distance_km` | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 | 4.13 | 1.0649 |
| `actual_delivery_min` | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 | 50.93 | 2.5992 |
| `restaurant_rating` | 2.50 | 3.70 | 4.10 | 4.40 | 5.00 | 4.08 | -0.1368 |

**Most skewed column:** `order_value_inr` (skewness 12.5939) is by far the most skewed because its distribution has a heavy right tail topped by 8 injected extreme values between 4,999 INR and 8,874 INR, pulling the mean (396.19 INR) well above the median (311.00 INR).

## (b) Outliers by the 1.5 x IQR Rule

Fences: lower = `Q1 - 1.5 * IQR`, upper = `Q3 + 1.5 * IQR`.

| Column | Q1 | Q3 | IQR | Lower Fence | Upper Fence | Low Outliers | High Outliers | Total Outliers |
|---|---|---|---|---|---|---|---|---|
| `order_value_inr` | 245.00 | 429.00 | 184.00 | -31.00 | 705.00 | 0 | 410 | 410 |
| `delivery_distance_km` | 2.40 | 5.40 | 3.00 | -2.10 | 9.90 | 0 | 105 | 105 |
| `actual_delivery_min` | 39.00 | 59.00 | 20.00 | 9.00 | 89.00 | 0 | 105 | 105 |
| `restaurant_rating` | 3.70 | 4.40 | 0.70 | 2.65 | 5.45 | 12 | 0 | 12 |

(Note: on the raw 4,080-row file before deduplication, the outlier counts are 421, 106, 108, and 13 respectively.)

## (c) Numeric Correlations with `refund_requested` (Sorted by |r|)

| Feature | Pearson `r` | `|r|` |
|---|---|---|
| `actual_delivery_min` | 0.3323 | 0.3323 |
| `restaurant_rating` | -0.1226 | 0.1226 |
| `order_hour` | 0.0784 | 0.0784 |
| `items_count` | 0.0503 | 0.0503 |
| `avg_order_value_inr` | 0.0366 | 0.0366 |
| `orders_last_90d` | -0.0364 | 0.0364 |
| `customer_tenure_days` | -0.0175 | 0.0175 |
| `delivery_distance_km` | 0.0161 | 0.0161 |
| `promised_eta_min` | 0.0143 | 0.0143 |
| `customer_age` | -0.0074 | 0.0074 |
| `order_value_inr` | 0.0032 | 0.0032 |

`actual_delivery_min` has the strongest linear association with refunds (0.3323), followed by `restaurant_rating` (-0.1226).

## (d) Refund Rate by Group

### By `city_tier`

| `city_tier` | Orders | Refunds | Refund Rate (%) |
|---|---|---|---|
| Metro | 3183 | 320 | 10.053 |
| Tier-2 | 817 | 107 | 13.097 |

### By `payment_mode`

| `payment_mode` | Orders | Refunds | Refund Rate (%) |
|---|---|---|---|
| Card | 743 | 80 | 10.767 |
| Cash on Delivery | 694 | 84 | 12.104 |
| UPI | 2157 | 217 | 10.060 |
| Wallet | 406 | 46 | 11.330 |

### By `weather`

| `weather` | Orders | Refunds | Refund Rate (%) |
|---|---|---|---|
| Clear | 3230 | 314 | 9.721 |
| Rain | 770 | 113 | 14.675 |

Tier-2 orders (13.097% vs 10.053%), Rain orders (14.675% vs 9.721%), and Cash on Delivery / Wallet orders show higher refund rates than their counterparts.
