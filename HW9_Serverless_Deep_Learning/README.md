# Homework 9 — Serverless Deep Learning

## 1. Prepare the environment

Run these commands from this directory (PowerShell commands work too):

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
python download_assets.py
python -m pip install -r requirements.txt
```

Keep `hair_classifier_v1.onnx` and `hair_classifier_v1.onnx.data` in this
directory together. Do not replace the reference model with a newly trained
checkpoint. Keep the provided `asset_manifest.json` here if supplied.

## 2. Answer Questions 1–4

```bash
python inspect_and_answer.py
```

The script prints the graph input/output names, Q3 first normalized R-channel
value, and Q4 reference-model probability. Use the printed values rounded to
three decimals in the homework form.

## 3. Test the Lambda handler locally

```bash
python smoke_test.py
```

The smoke test checks both direct-event and API Gateway-style events.

## 4. Build and invoke the Lambda container

Docker Desktop must be running. Build from this directory:

```bash
docker build -t mlzoomcamp-2026-serverless .
```

Run the container:

```bash
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless
```

In a second terminal, invoke it:

```bash
curl -s -XPOST "http://localhost:9000/2015-03-31/functions/function/invocations" `
  -H "Content-Type: application/json" `
  -d '{"image_url":"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"}'
```

For PowerShell, the backtick is the line-continuation character. Alternatively,
paste the curl command on one line.

The returned Lambda payload is a JSON string in `body`. Read
`straight_probability` from that body for Question 6. It should match Q4 to
rounding tolerance.

## 5. Homework multiple-choice answers

- Q1: inspect the model output printed by the script (the reference interface
  is expected to expose the `output` node).
- Q2: `200x200`.
- Q5: `public.ecr.aws/lambda/python:3.13`.
- Q3, Q4 and Q6: run the scripts/commands above; do not guess these numeric
  values.

## 6. Suggested order

1. Download assets and retain the manifest.
2. Install requirements.
3. Run `python inspect_and_answer.py`.
4. Run `python smoke_test.py`.
5. Build and invoke the Docker container.
6. Submit Q1–Q6 and your learning-in-public post URL.
