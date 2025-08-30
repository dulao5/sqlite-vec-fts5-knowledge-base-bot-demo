# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /knowledge_base_bot

# 1. Install dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    tar \
    file \
    libsqlite3-dev \
    build-essential \
    gettext-base \
    git \
    && rm -rf /var/lib/apt/lists/*

# 2. Download the correct, hard-coded binary based on architecture.
# This is the simplest, most direct, and most robust approach.
ARG TARGETARCH
RUN case ${TARGETARCH} in       "amd64") DOWNLOAD_URL="https://github.com/asg017/sqlite-vec/releases/download/v0.1.6/sqlite-vec-0.1.6-loadable-linux-x86_64.tar.gz" ;;       "arm64") DOWNLOAD_URL="https://github.com/asg017/sqlite-vec/releases/download/v0.1.6/sqlite-vec-0.1.6-loadable-linux-aarch64.tar.gz" ;;       *) echo "Unsupported architecture: ${TARGETARCH}" && exit 1 ;;     esac &&     echo "Downloading from ${DOWNLOAD_URL}" &&     wget -q "${DOWNLOAD_URL}" -O vec.tar.gz &&     tar -xzf vec.tar.gz &&     mv *.so /usr/local/lib/vec0.so &&     rm -rf vec.tar.gz &&     ldconfig

# 3. Copy requirements file and install other dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Download the spaCy model
RUN python -m spacy download en_core_web_sm

# 5. Copy the rest of the application's code
COPY . .

# Make port 8501 available
EXPOSE 8501

# Define environment variable
ENV OPENAI_API_KEY=${OPENAI_API_KEY}

# Run the Streamlit app
CMD ["streamlit", "run", "app/main.py", "--server.port=8501", "--server.address=0.0.0.0"]