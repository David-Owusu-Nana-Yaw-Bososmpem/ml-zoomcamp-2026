FROM public.ecr.aws/lambda/python:3.13

COPY requirements-lambda.txt .
RUN python -m pip install --no-cache-dir -r requirements-lambda.txt

COPY hair_classifier_v1.onnx ${LAMBDA_TASK_ROOT}/
COPY hair_classifier_v1.onnx.data ${LAMBDA_TASK_ROOT}/
COPY hair_model.py ${LAMBDA_TASK_ROOT}/
COPY lambda_function.py ${LAMBDA_TASK_ROOT}/

CMD ["lambda_function.lambda_handler"]
