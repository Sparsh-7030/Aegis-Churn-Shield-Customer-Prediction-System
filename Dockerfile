# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# Install dependencies
# Using --no-cache-dir to keep the image size small
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code and model artifact into the container
# This includes api_app.py, churn_prediction_pipeline.pkl, and any other files
COPY api_app.py .
COPY churn_prediction_pipeline.pkl .

# Make port 8000 available to the world outside this container
EXPOSE 8000

# Run the uvicorn server, binding it to 0.0.0.0 for external access
# uvicorn runs the FastAPI application named 'app' inside the 'api_app' file
CMD ["uvicorn", "api_app:app", "--host", "0.0.0.0", "--port", "8000"]