"""AWS Lambda-compatible handler for the ONNX hair classifier."""
import json
from hair_model import SAMPLE_URL, predict_url

def _response(status_code, payload):
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload),
    }

def lambda_handler(event, context):
    try:
        # API Gateway proxy events carry the request JSON as a string in body.
        if isinstance(event, dict) and "body" in event:
            body = event["body"]
            if isinstance(body, str):
                payload = json.loads(body) if body else {}
            elif isinstance(body, dict):
                payload = body
            else:
                payload = {}
        else:
            payload = event if isinstance(event, dict) else {}

        image_url = payload.get("image_url", SAMPLE_URL)
        if not isinstance(image_url, str) or not image_url.startswith(("http://", "https://")):
            return _response(400, {"error": "image_url must be a valid HTTP(S) URL"})

        probability = predict_url(image_url)
        return _response(200, {
            "straight_probability": probability,
            "straight": bool(probability >= 0.5),
        })
    except Exception as exc:
        return _response(500, {"error": str(exc)})
