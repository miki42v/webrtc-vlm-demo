# Stage 1: Define the Python environment for the server
FROM python:3.9-slim

# Set the working directory inside the container
WORKDIR /app

# Copy the Python requirements file (we will create this in a later step)
# For now, we will just install libraries directly
# COPY requirements.txt .
# RUN pip install --no-cache-dir -r requirements.txt

# Install the required Python libraries for server-side inference and WebRTC
RUN pip install --no-cache-dir aiortc aiohttp numpy opencv-python onnxruntime

# Copy the server and frontend code into the container
COPY ./server /app/server
COPY ./frontend /app/frontend

# Copy startup scripts
COPY ./start.sh /app/
RUN chmod +x /app/start.sh

# Expose the port for the frontend and any signaling server
EXPOSE 3000
EXPOSE 8080

# The command to run the application will be managed by docker-compose and start.sh
CMD ["/app/start.sh"]