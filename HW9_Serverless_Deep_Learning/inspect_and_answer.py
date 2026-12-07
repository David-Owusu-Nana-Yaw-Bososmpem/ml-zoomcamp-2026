"""Print ONNX interface and the exact Homework 9 Q3/Q4 values."""
import onnxruntime as ort
from hair_model import MODEL_PATH, SAMPLE_URL, download_image, prepare_image, predict_image

def main():
    session = ort.InferenceSession(
        str(MODEL_PATH), providers=["CPUExecutionProvider"]
    )
    print("Inputs:")
    for item in session.get_inputs():
        print(f"  name={item.name}, shape={item.shape}, type={item.type}")
    print("Outputs:")
    for item in session.get_outputs():
        print(f"  name={item.name}, shape={item.shape}, type={item.type}")

    image = download_image(SAMPLE_URL)
    tensor = prepare_image(image)
    first_r = float(tensor[0, 0, 0, 0])
    probability = predict_image(image)

    print(f"\nQ1 output node name: {session.get_outputs()[0].name}")
    print("Q2 target size: 200x200")
    print(f"Q3 first normalized R value: {first_r:.3f}")
    print(f"Q4 straight_probability: {probability:.3f}")

if __name__ == "__main__":
    main()
