#!/bin/bash

# Set a default mode to 'wasm' if the MODE variable is not provided.
# This ensures it can run on modest laptops by default[cite: 10].
MODE=${MODE:-wasm}

echo "--- Starting Application in '$MODE' mode ---"

# Logic to run different commands based on the mode.
if [ "$MODE" = "server" ]; then
    echo "Starting Python server for signaling and inference..."
    # Run the Python server in the background.
    # This server will handle WebRTC connections and run the object detection model.
    python3 /app/server/main.py &

    echo "Starting web server for the frontend..."
    # Serve the frontend files from the /app/frontend directory on port 3000.
    python3 -m http.server --directory /app/frontend 3000

elif [ "$MODE" = "wasm" ]; then
    echo "Starting web server for the frontend (WASM mode)..."
    # In WASM mode, all inference happens in the browser, so we only need to
    # serve the static HTML, CSS, and JavaScript files.
    python3 -m http.server --directory /app/frontend 3000

else
    echo "Error: Unknown mode '$MODE'. Please use 'server' or 'wasm'."
    exit 1
fi