#!/bin/bash

# Startup Script for Face Recognition System
# Starts both API server and Streamlit UI

echo "=========================================="
echo "Face Recognition System - Startup"
echo "=========================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install/update dependencies
echo "Installing dependencies..."
pip install -r requirements.txt --quiet

echo ""
echo "=========================================="
echo "Starting Services"
echo "=========================================="
echo ""

# Start FastAPI server in background
echo "Starting API Server on http://localhost:8000"
python api_server.py > api_server.log 2>&1 &
API_PID=$!
echo "API Server PID: $API_PID"

# Wait for API to start
sleep 3

# Start Streamlit UI
echo "Starting Streamlit UI on http://localhost:8501"
echo ""
echo "=========================================="
echo "System Ready!"
echo "=========================================="
echo ""
echo "📱 Streamlit UI: http://localhost:8501"
echo "🔧 API Docs: http://localhost:8000/docs"
echo "📊 API Status: http://localhost:8000/status"
echo ""
echo "Press Ctrl+C to stop all services"
echo ""

# Start Streamlit (this will block)
streamlit run streamlit_app.py

# Cleanup when Streamlit exits
echo ""
echo "Shutting down services..."
kill $API_PID 2>/dev/null
echo "Services stopped."