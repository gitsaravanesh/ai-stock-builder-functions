# Build context is the repository root, so the shared common/ package can be copied.
FROM public.ecr.aws/lambda/python:3.13
ENV HOME=/tmp
COPY next_trading_day/requirements.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir -r requirements.txt --target "${LAMBDA_TASK_ROOT}"
COPY common/ ${LAMBDA_TASK_ROOT}/common/
COPY next_trading_day/app.py ${LAMBDA_TASK_ROOT}/
CMD ["app.lambda_handler"]
