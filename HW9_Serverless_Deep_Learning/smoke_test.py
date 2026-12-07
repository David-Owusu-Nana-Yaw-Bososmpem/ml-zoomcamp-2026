"""Exercise the Lambda handler locally using the fixed sample image."""
import json
from hair_model import SAMPLE_URL
from lambda_function import lambda_handler

def main():
    event = {"image_url": SAMPLE_URL}
    result = lambda_handler(event, None)
    print("Direct event response:")
    print(json.dumps(result, indent=2))
    assert result["statusCode"] == 200, result
    payload = json.loads(result["body"])
    assert "straight_probability" in payload
    assert isinstance(payload["straight"], bool)

    api_event = {"body": json.dumps(event)}
    api_result = lambda_handler(api_event, None)
    print("\nAPI Gateway-style response:")
    print(json.dumps(api_result, indent=2))
    assert api_result["statusCode"] == 200, api_result
    api_payload = json.loads(api_result["body"])
    assert abs(payload["straight_probability"] -
               api_payload["straight_probability"]) < 1e-7
    print("\nSmoke test passed.")

if __name__ == "__main__":
    main()
