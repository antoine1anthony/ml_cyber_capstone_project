FROM python:3.9-slim

# Set work directory
WORKDIR /app

# Copy dependency files first to leverage Docker cache
COPY requirements.txt /app/requirements.txt

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . /app

# Expose Streamlit port
EXPOSE 8501

# Set environment variables to avoid Streamlit prompts
ENV PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Default command to run the Streamlit app
CMD ["streamlit", "run", "streamlit_app.py"]