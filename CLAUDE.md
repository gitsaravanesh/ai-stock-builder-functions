# Stock AI Lambda functions: context

This repository holds three independent AWS Lambda functions that screen Nifty 50
stocks for one-day drops, ask Amazon Bedrock for a next-session outlook, store
JSON in S3, and score the predictions after the close. A separate repository,
`gitsaravanesh/stock-ai-builder-frontend`, renders these JSON files. Nothing in
this repo serves HTTP; S3 is the only interface between the Lambdas and the UI.

Experimental research only. Every report carries a "Not financial advice" warning.

## At a glance

| Folder | Lambda name | When it runs (IST) | Reads | Writes (S3, `YYYY/MM/DD/` prefix) | Calls Bedrock |
|---|---|---|---|---|---|
| `before_market/` | `stock-function` | Morning, before the 09:15 open (schedule lives in EventBridge, not in this repo) | Yahoo Finance, Google News RSS | `stock_analysis_dataset.json`, `stock_ai_report.json` | Yes, full research prompt |
| `after_market/` | `stock-after-function` | After the 15:30 close (schedule not in this repo) | `stock_ai_report.json` (same day), Yahoo Finance | `evaluation.json` | No |
| `next_trading_day/` | `stock-next-day-function` | 16:00, weekdays: EventBridge `cron(30 10 ? * MON-FRI *)` UTC | Yahoo Finance | `next_trading_day_dataset.json`, `next_trading_day_report.json` | Yes, short prompt |

Shared defaults: region `us-east-1`, bucket `saravanesh-stock-ai-results`,
timezone `Asia/Kolkata`, model `us.amazon.nova-2-lite-v1:0` (Amazon Nova 2 Lite,
via the Bedrock Converse API), `DROP_THRESHOLD=-1.0`, `MAX_STOCKS=5`,
`HISTORY_PERIOD=5y`.

## Daily timeline and S3 layout

For a trading day D (with D-1 the previous session and D+1 the next):

```
~morning D   before_market     -> D/stock_analysis_dataset.json
                                  D/stock_ai_report.json        (prediction: close D vs close D-1)
15:30 D      NSE cash close
after close  after_market      <- D/stock_ai_report.json
                                -> D/evaluation.json            (scores that prediction against close D)
16:00 D      next_trading_day  -> D/next_trading_day_dataset.json
                                  D/next_trading_day_report.json (preliminary: close D+1 vs close D)
~morning D+1 before_market     -> D+1/stock_ai_report.json      (full research for the same D+1 session)
```

Important consequences:

- The S3 prefix is the IST calendar date the job runs (`next_trading_day` uses
  the session date, which is the same day unless backfilled).
- The 16:00 "early look" for D+1 is stored under **D**, while the morning
  report for D+1 is stored under **D+1**. Both predict the same session. Once
  the D+1 morning report exists, the early look is superseded. The UI should
  compare `next_trading_day_report.session_date` with the morning report's
  date to decide whether to hide it.
- `after_market` only evaluates `stock_ai_report.json`. The early look is never
  scored.
- "Today's close" in the morning prompt means the latest bar Yahoo returns,
  which before the open is D-1's close. `after_market` uses the close before D
  as its reference, so the scoring is consistent with that reading.

## Universe and screening

All three files hardcode the same 50 tickers (`NIFTY_50`, `.NS` suffix, includes
`ETERNAL.NS`, `JIOFIN.NS`, `MAXHEALTH.NS`, `TATAMOTORS.NS`). Change the list in
**both** `before_market/app.py` and `next_trading_day/app.py`.

Screening: percentage change of the latest close versus the previous available
session close (not the previous calendar day). Eligible if
`change_percent <= DROP_THRESHOLD`. Sorted by largest decline, top `MAX_STOCKS`
kept.

- `next_trading_day`: `DROP_THRESHOLD = -abs(env)`, so `1.0` and `-1.0` both mean a 1% loss.
- `before_market`: uses the env value as-is, so a positive value would select gainers.

## `before_market/app.py`: morning research report

Entry: `lambda_handler(event, context)` -> `main()`. The event is ignored.

Steps:

1. **Market snapshot** (`get_market_snapshot`): for each ticker, `yf.Ticker().history(period="10d")`,
   compares the last two closes. Row: `ticker`, `market_data_date`, `previous_close`,
   `current_close`, `change_percent`, `change_percent_raw`, `volume`. If no ticker
   returns data, the run raises (no fake "zero eligible" report).
2. **Screen** (`select_candidates`). If nothing qualifies, it writes a
   `stock_ai_report.json` with `ranked_candidates: []` and a `message`, then stops.
3. **Build a record per candidate** (`build_stock_record`), 0.5 s apart:
   - `company`: `yf.Ticker().info` `longName`/`shortName`, falling back to the ticker without `.NS`.
   - `historical` (`get_historical_analysis`), from 5 years of daily bars:
     - `latest`: date, close, volume, RSI(14), SMA20, SMA50, MACD, MACD signal (via the `ta` package).
     - `historical_statistics`: `similar_drop_events` (count of past days at or below the threshold that have 5 sessions after them), `historical_recovery_rate_percent` (**5-day** positive rate), `average_next_day_return_percent`, `average_five_day_return_percent`. There is no next-day hit rate here.
     - `similar_drop_events`: last 20 events with 1/3/5-day returns.
     - `recent_history`: last 30 daily rows of OHLCV plus indicators.
   - `news` (`get_news`): Google News RSS for `"<company>" stock OR shares`, en-IN, last 7 days, up to `MAX_NEWS` (10). `title`, `summary` (raw HTML from the feed), `url`, `published`, `source`.
   - `fundamentals` (`get_fundamentals`): 21 `info` fields (sector, market cap, P/E, P/B, ROE, margins, growth, debt, cash flow, analyst recommendation).
4. Uploads the list of records as `stock_analysis_dataset.json`. This is the exact data sent to the model.
5. **Bedrock** (`analyze_with_bedrock`), one Converse call per stock, `temperature 0.1`,
   `maxTokens` `BEDROCK_MAX_TOKENS` (4000). The system prompt sets an evidence-only, conservative
   analyst role. The user prompt embeds the record as pretty-printed JSON and asks for exactly these fields:
   `ticker`, `company`, `overall_score` (0 bearish, 50 neutral, 100 bullish),
   `next_day_probability_positive_percent`, `expected_next_day_move_percent`,
   `expected_range_low_percent`, `expected_range_high_percent`, `news_score`,
   `technical_score`, `historical_score`, `fundamental_score`, `risk_score`
   (0 low, 100 high), `news_assessment`, `historical_assessment`,
   `technical_assessment`, `fundamental_assessment`, `bullish_factors[]`,
   `bearish_factors[]`, `key_catalyst`, `key_risk`,
   `verdict` (`STRONG_CANDIDATE | CANDIDATE | WATCH | AVOID`), `reasoning`.
   The text is parsed with `parse_model_json` (strips code fences, falls back to the
   outermost `{...}`). A failed call or parse becomes `{ticker, company, error}`.
6. **Report** (`create_final_report`) -> `stock_ai_report.json`:
   `generated_at`, `timezone`, `description`, `screening_rule`, `stocks_scanned`,
   `stocks_eligible`, `stocks_selected` (successful analyses only),
   `stocks_requested`, `model`, `warning`, `ranked_candidates` (model outputs
   without errors, sorted by `overall_score` descending). Errored stocks are
   dropped from the report but remain visible in the dataset and logs.

Return: `200` with `{message, s3_bucket, date_prefix, stocks_scanned, stocks_eligible, stocks_analyzed}`, or `500` with `{message, error, date_prefix}`.

Env vars: `AWS_REGION`, `S3_BUCKET`, `BEDROCK_MODEL_ID`, `DROP_THRESHOLD`,
`MAX_STOCKS`, `HISTORY_PERIOD`, `MAX_NEWS`, `HTTP_TIMEOUT_SECONDS` (15),
`BEDROCK_MAX_TOKENS` (4000).

Dependencies: `boto3 feedparser numpy pandas requests yfinance ta`.

## `after_market/app.py`: same-day evaluation

Entry: `lambda_handler` -> `main()`. The event is ignored. Evaluation date is today in IST.

1. Reads `D/stock_ai_report.json` (`PREDICTION_FILENAME`). If it is missing (`NoSuchKey`, `404`, `NotFound`), returns `SKIPPED`.
2. For each `ranked_candidates[]` entry (`evaluate_candidate`):
   - Validates `next_day_probability_positive_percent` (0 to 100), `expected_next_day_move_percent`, and the expected range (low <= high). Any invalid value marks the row `FAILED` with an `error`.
   - Downloads `HISTORY_LOOKBACK_DAYS` (15) days and finds the close **on** D (actual) and the last close **before** D (reference). If there is no bar for D, it raises `NoSessionBarError`.
   - `actual_return_percent` = (actual - reference) / reference × 100. `actual_direction` is `POSITIVE`, `NEGATIVE` or `FLAT`.
   - **`predicted_direction` comes from the sign of `expected_next_day_move_percent`.** Probability is used only when the expected move is exactly 0 (>= 50 means POSITIVE).
   - `direction_correct` (null when FLAT), `expected_move_error_percent`, `absolute_move_error_percent`, `inside_expected_range`, `probability_squared_error` (Brier: (p/100 - outcome)², with outcome 1 only for a positive return).
3. If **every** row failed with `NoSessionBarError` (holiday, or close not published yet), returns `SKIPPED` and writes nothing.
4. Otherwise writes `D/evaluation.json` (`EVALUATION_FILENAME`): `generated_at`,
   `timezone`, `prediction_date`, `evaluation_date`, `description`,
   `prediction_file`, `model`, `screening_rule`, `stocks_requested`,
   `stocks_selected_in_prediction`, `stocks_evaluated`, `stocks_failed`,
   `correct_predictions`, `incorrect_predictions`, `direction_accuracy_percent`,
   `average_absolute_move_error_percent`, `range_accuracy_percent`,
   `average_probability_squared_error`, `results[]` (one row per stock with the
   fields above plus `overall_score`, `verdict`, `reference_date`/`close`,
   `actual_date`/`close`).

Return: `200` with `{status: COMPLETED | SKIPPED, ...}`, or `500` with `{status: FAILED, error}`.

Env vars: `AWS_REGION`, `S3_BUCKET`, `PREDICTION_FILENAME`, `EVALUATION_FILENAME`,
`HISTORY_LOOKBACK_DAYS`. Dependencies: `boto3 yfinance pandas numpy`.

## `next_trading_day/app.py`: 16:00 preliminary outlook ("early look")

Entry: `lambda_handler(event, context)` -> `main(event)`. Optional event keys:

- `session_date` (`YYYY-MM-DD`): backfill a past weekday. Defaults to today in IST.
- `allow_open_session: true`: skip the "market must be closed" guard (testing only).

Steps:

1. **Readiness** (`session_ready`): skips weekends, future dates, and today before 15:45 IST.
2. **Session scan** (`get_session_snapshot`): for each ticker, downloads 15 days ending on the
   session date and computes the session close versus the previous available close
   (`session_move`). It needs at least `MIN_SESSION_BARS` (40) tickers with a bar for D.
   Otherwise it waits `RETRY_WAIT_SECONDS` (60), scans once more, and then returns `SKIPPED`
   rather than reusing yesterday's bar.
3. **Screen** (`select_losers`); `drop_rank` 1..N is assigned. If nothing qualifies, it writes the
   report with an empty `candidates[]` and a `message`.
4. **Per candidate** (`analyse_candidate`), 0.5 s apart:
   - `company` from `yf.Ticker().info`.
   - `historical` (`summarise_history`) from 5 years of bars: `latest` (close, RSI, SMA20,
     SMA50, MACD, signal, `close_vs_sma20_percent`), `historical_statistics`
     (`similar_drop_events`, `historical_next_day_increase_count`,
     `historical_next_day_increase_rate_percent`, `average_next_day_return_percent`,
     `historical_five_day_recovery_rate_percent`, `average_five_day_return_percent`,
     `historical_bias` `INCREASE | DECREASE | UNKNOWN`), `recent_similar_drops` (last 8).
   - No news and no fundamentals.
   - Model input: `{analysis_timestamp, ticker, company, session, historical, question}`.
5. **Bedrock**, one Converse call per stock, `temperature 0.1`, `maxTokens` 2000. Asks for
   `ticker`, `company`, `probability_positive_percent`, `expected_next_day_move_percent`,
   `expected_range_low_percent`, `expected_range_high_percent`, `reason`, `key_risk`.
   `outlook_from_model` validates the probability (it raises if missing or outside 0 to 100),
   nulls an invalid range, and **derives everything else from the probability**:
   `will_increase` (p >= 50), `predicted_direction`, `verdict` (`INCREASE | DECREASE`),
   `confidence` (`LOW` when 40 < p < 60, otherwise `HIGH`).
6. **Rows** (`build_candidate`): the session fields, flattened historical stats, and the
   outlook. `status` is `SUCCESS` (outlook present), `PARTIAL` (model failed; data present,
   with `error`) or `FAILED` (unexpected exception). `history_error` is set when history
   could not be built.
7. Writes `next_trading_day_dataset.json` (the exact model inputs) and
   `next_trading_day_report.json`: `generated_at`, `timezone`,
   `run_type: next_trading_day`, `title: "Next Trading Day"`, `preliminary: true`,
   `session_date`, `outlook_for`, `description`, `screening_rule`, `schedule`, `model`,
   `warning`, coverage counts (`stocks_in_universe`, `stocks_with_session_bar`,
   `stocks_missing_session_bar`, `stocks_download_failed`, `stocks_eligible`,
   `stocks_selected`, `stocks_requested`, `stocks_with_outlook`, `stocks_partial`,
   `stocks_failed`), and `candidates[]` (in drop-rank order, failures included).

Return: `200` with `{status: COMPLETED | SKIPPED, ...keys and counts}`, or `500` with `{status: FAILED, error}`.

Env vars: `AWS_REGION`, `S3_BUCKET`, `BEDROCK_MODEL_ID`, `DROP_THRESHOLD`,
`MAX_STOCKS`, `HISTORY_PERIOD`, `BEDROCK_MAX_TOKENS` (2000),
`HISTORY_LOOKBACK_DAYS` (15), `MIN_SESSION_BARS` (40), `REPORT_FILENAME`,
`DATASET_FILENAME`, `RETRY_WAIT_SECONDS` (60). Lambda timeout should be at least 10 minutes.

Dependencies: `boto3 numpy pandas yfinance ta`.

## Field name differences the UI must handle

| Concept | Morning `stock_ai_report.json` | Early look `next_trading_day_report.json` | `evaluation.json` |
|---|---|---|---|
| List of stocks | `ranked_candidates` | `candidates` | `results` |
| Probability up | `next_day_probability_positive_percent` | `probability_positive_percent` | `positive_probability_percent` |
| Expected move | `expected_next_day_move_percent` | `expected_next_day_move_percent` | `expected_move_percent` |
| Latest close | inside the dataset only (`market_snapshot.current_close`) | `close` | `actual_close` |
| Verdict | `STRONG_CANDIDATE / CANDIDATE / WATCH / AVOID` | `INCREASE / DECREASE` | copied from the morning report |
| Direction rule | not stated in the report | from probability (>= 50 is up) | from expected-move sign |
| Failed stocks | removed from the list | kept, with `status` and `error` | kept, `status: FAILED` |

## Shared implementation notes

- Each Lambda is a single `app.py`; there is no shared module. Helpers
  (`clean_number`, `safe_float`, `json_dumps`, `parse_model_json`,
  `upload_json_to_s3`, the ticker list) are copied between files. Change them in
  every copy.
- boto3 clients use `retries=3 (standard)`, `connect_timeout=5`, `read_timeout=30`.
- `yf.set_tz_cache_location("/tmp/yfinance")` and `ENV HOME=/tmp` in the Dockerfile
  are required because Lambda's filesystem is read-only apart from `/tmp`.
- All JSON is written with `allow_nan=False`; values go through `clean_number` or
  `round_or_none` to turn NaN or inf into `null`.
- Yahoo bars are matched by exchange-local date (`tz_localize(None)` then `.date()`).
- Bedrock prompts live inline in each `analyze_with_bedrock`. The output is free-text
  JSON, not tool use or structured output.
- No tests exist. Each file runs locally with `python app.py` (requires AWS
  credentials with S3 and Bedrock access, plus network access to Yahoo Finance).

## Build and deploy

- Each folder has a `Dockerfile` based on `public.ecr.aws/lambda/python:3.13`. It installs
  `requirements.txt` (unpinned versions) and runs `CMD ["app.lambda_handler"]`.
- `.github/workflows/{before-market,after-market,next-trading-day}.yml` trigger on a push to
  `main` that touches that folder (or on manual dispatch). They build, push to ECR repo
  `stock-ai` with tags `<job>-latest` and `<job>-<sha>`, then run
  `aws lambda update-function-code` with the SHA tag and wait for the update to finish.
- Workflows authenticate with the `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` secrets.
  The README still describes OIDC; the README is out of date on this point.
- `before-market.yml` hardcodes the registry host in the image URI. The other two use
  the ECR login output.
- Repository variables: `AWS_REGION`, `ECR_REPOSITORY`.
- The workflows only update function code. Lambda functions, IAM roles (S3 read/write on
  the bucket, `bedrock:InvokeModel` for the Nova inference profile) and EventBridge
  schedules are created by hand.

## Known gaps and risks

- `before_market` has no weekend or holiday guard and does not check that
  `market_data_date` is the previous session. On a holiday morning it analyses
  stale bars; `after_market` then skips because there is no bar for D.
- `before_market` accepts a positive `DROP_THRESHOLD` literally (it would select gainers).
- `after_market` scores direction by the expected-move sign, while the morning prompt
  does not require the probability and the move to agree. A "58% up, -0.2% move"
  prediction is scored as NEGATIVE.
- The morning record has no next-day hit rate, only a 5-day recovery rate
  (`historical_recovery_rate_percent`), which the model can mistake for a next-day
  probability.
- News summaries are raw HTML and untrusted text, sent straight into the prompt.
- Sub-scores (`news_score`, `technical_score`, `historical_score`, `fundamental_score`)
  and verdict labels have no defined scale or thresholds in the prompt.
- A stock whose Bedrock call fails is silently dropped from `ranked_candidates`.
- Requirements are unpinned, so a rebuild can pull new yfinance or pandas versions.
- Morning and after-market schedules are not recorded in this repo.
