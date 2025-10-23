# Face Recognition Web Application Guide

## 🎯 Overview

A complete web-based face recognition system with:
- **FastAPI Backend** - REST API for face recognition
- **Streamlit UI** - Interactive web interface with live camera feed
- **Real-time Alerts** - Browser notifications when faces are recognized
- **Database Management** - Add/remove people through the web interface

## 🏗️ System Architecture

```
┌─────────────────┐         ┌──────────────────┐         ┌─────────────────┐
│                 │         │                  │         │                 │
│  Laptop Camera  │────────▶│  Streamlit UI    │────────▶│   FastAPI       │
│                 │         │  (Port 8501)     │         │   (Port 8000)   │
└─────────────────┘         └──────────────────┘         └─────────────────┘
                                     │                            │
                                     │                            │
                                     ▼                            ▼
                            ┌──────────────────┐         ┌─────────────────┐
                            │   User Browser   │         │  Face Database  │
                            │   + Alerts       │         │  + ML Model     │
                            └──────────────────┘         └─────────────────┘
```

## 📁 New Files Created

1. **api_server.py** - FastAPI backend server
2. **streamlit_app.py** - Streamlit web UI
3. **setup_system.py** - Interactive configuration script
4. **start_system.sh** - One-command startup script
5. **WEB_APP_GUIDE.md** - This guide

## 🚀 Quick Start (3 Steps)

### Step 1: Train a Model (If you haven't already)

```bash
python main.py \
    --train \
    --loss_type arcface \
    --model_type resnet50 \
    --pretrained \
    --epochs 30 \
    --build_database \
    --visualize
```

### Step 2: Configure the System

```bash
python setup_system.py
```

Follow the interactive prompts. The script will auto-detect your latest trained model and database.

### Step 3: Start the Web Application

```bash
./start_system.sh
```

This starts both the API server and Streamlit UI automatically!

**Access the application:**
- 📱 Streamlit UI: http://localhost:8501
- 🔧 API Docs: http://localhost:8000/docs
- 📊 API Status: http://localhost:8000/status

## 🎮 Using the Web Interface

### Main Features

#### 1. Live Camera Feed
- Select your camera from the dropdown
- Click "▶️ Start Camera" to begin
- Face recognition runs automatically
- Results overlay on video feed

#### 2. Real-Time Alerts
- **Green Alert**: Known person detected
  - Shows name and confidence %
  - Pulsing animation
- **Red Alert**: Unknown person detected
  - Warning message displayed

#### 3. Recognition Results Panel
- Shows top 3 matches
- Displays confidence scores
- Color-coded by confidence:
  - 🟢 Green: >70% (High confidence)
  - 🟡 Yellow: 50-70% (Medium)
  - 🔴 Red: <50% (Low)

#### 4. Database Management Sidebar
- View all people in database
- See statistics (total persons, images)
- Refresh database
- Configure detection settings

### Configuration Options

**Detection Settings:**
- **Confidence Threshold**: Minimum confidence to trigger alert (default: 0.7)
- **Recognition Interval**: Time between recognition attempts (default: 0.5s)

## 🔧 API Endpoints

### Core Endpoints

#### GET /status
Check system status and database statistics

```bash
curl http://localhost:8000/status
```

Response:
```json
{
  "initialized": true,
  "num_persons": 29,
  "total_images": 63570,
  "model_type": "resnet50",
  "embedding_dim": 512
}
```

#### POST /recognize/image
Recognize face from uploaded image

```bash
curl -X POST http://localhost:8000/recognize/image \
  -F "file=@test_image.jpg"
```

Response:
```json
{
  "recognized": true,
  "matches": [
    {
      "person_id": "person_0001",
      "name": "John Doe",
      "distance": 0.234,
      "confidence": 0.766
    }
  ]
}
```

#### POST /configure
Configure the system (model and database paths)

```bash
curl -X POST "http://localhost:8000/configure" \
  -H "Content-Type: application/json" \
  -d '{
    "model_path": "path/to/model.pth",
    "database_path": "path/to/database.pkl",
    "model_type": "resnet50",
    "embedding_dim": 512,
    "threshold": 0.5
  }'
```

### Database Management Endpoints

#### GET /database/persons
List all persons in database

```bash
curl http://localhost:8000/database/persons
```

#### POST /database/add_person
Add new person to database

```bash
curl -X POST http://localhost:8000/database/add_person \
  -F "person_id=new_person_001" \
  -F "name=Jane Smith" \
  -F "files=@photo1.jpg" \
  -F "files=@photo2.jpg"
```

#### DELETE /database/person/{person_id}
Remove person from database

```bash
curl -X DELETE http://localhost:8000/database/person/person_0001
```

## 📖 Detailed Usage

### Scenario 1: Running the System

```bash
# 1. Configure (first time only)
python setup_system.py

# 2. Start everything
./start_system.sh

# 3. Open browser to http://localhost:8501

# 4. Click "Start Camera"

# 5. When done, press Ctrl+C to stop
```

### Scenario 2: Manual Startup (Alternative)

```bash
# Terminal 1: Start API Server
python api_server.py

# Terminal 2: Start Streamlit UI
streamlit run streamlit_app.py
```

### Scenario 3: Adding New Person via API

```python
import requests

# Upload photos
files = [
    ('files', open('person1_img1.jpg', 'rb')),
    ('files', open('person1_img2.jpg', 'rb')),
]

data = {
    'person_id': 'emp_123',
    'name': 'Alice Johnson'
}

response = requests.post(
    'http://localhost:8000/database/add_person',
    files=files,
    data=data
)

print(response.json())
```

### Scenario 4: Programmatic Face Recognition

```python
import requests

# Recognize from file
with open('test.jpg', 'rb') as f:
    files = {'file': f}
    response = requests.post(
        'http://localhost:8000/recognize/image',
        files=files
    )

result = response.json()

if result['recognized']:
    person = result['matches'][0]
    print(f"Recognized: {person['name']}")
    print(f"Confidence: {person['confidence']*100:.1f}%")
else:
    print("Unknown person")
```

## ⚙️ Configuration File

The `api_config.json` file stores system configuration:

```json
{
  "model_path": "experiments_metric/resnet50_arcface_20231022/models/best_model.pth",
  "database_path": "experiments_metric/resnet50_arcface_20231022/face_database.pkl",
  "model_type": "resnet50",
  "embedding_dim": 512,
  "threshold": 0.5,
  "confidence_threshold": 0.3,
  "top_k": 3
}
```

**Parameters:**
- `threshold`: Distance threshold for matching (lower = stricter)
- `confidence_threshold`: Minimum confidence for alerts
- `top_k`: Number of top matches to return

## 🎨 Customization

### Change Alert Appearance

Edit `streamlit_app.py`, modify CSS in the `st.markdown()` section:

```python
st.markdown("""
<style>
    .alert-recognized {
        background-color: #YOUR_COLOR;
        color: #TEXT_COLOR;
    }
</style>
""", unsafe_allow_html=True)
```

### Adjust Recognition Speed

In `streamlit_app.py`, modify:

```python
processor.recognition_interval = 0.5  # Seconds between recognitions
```

Or use the slider in the UI sidebar.

### Change Camera Resolution

In `streamlit_app.py`:

```python
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
```

## 🚨 Troubleshooting

### Issue: API Server Won't Start

**Check:**
```bash
# See if port 8000 is in use
lsof -i :8000

# Kill existing process
kill -9 <PID>

# Or use different port
uvicorn api_server:app --port 8001
```

### Issue: Camera Not Found

**Try:**
```python
# Test cameras
import cv2

for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"Camera {i}: Available")
        cap.release()
    else:
        print(f"Camera {i}: Not available")
```

### Issue: Slow Recognition

**Solutions:**
1. Increase `recognition_interval` (process less frequently)
2. Reduce image size before sending to API
3. Use faster model (mobilenet instead of resnet50)
4. Lower camera resolution

### Issue: Low Accuracy

**Solutions:**
1. Lower `threshold` (stricter matching)
2. Add more photos per person to database
3. Improve lighting conditions
4. Use higher quality camera

### Issue: Browser Alert Not Showing

**Check:**
- Browser permissions for notifications
- Audio autoplay settings
- Console for JavaScript errors

## 📊 Performance Tips

### For Best Accuracy
```json
{
  "threshold": 0.4,
  "confidence_threshold": 0.2,
  "top_k": 5
}
```

### For Speed
```json
{
  "threshold": 0.6,
  "confidence_threshold": 0.4,
  "top_k": 1
}
```

### For Balance
```json
{
  "threshold": 0.5,
  "confidence_threshold": 0.3,
  "top_k": 3
}
```

## 🔒 Security Considerations

### Production Deployment

1. **Add Authentication**:
```python
from fastapi.security import HTTPBasic, HTTPBasicCredentials

security = HTTPBasic()

@app.post("/recognize/image")
async def recognize(file: UploadFile, credentials: HTTPBasicCredentials = Depends(security)):
    # Verify credentials
    ...
```

2. **Use HTTPS**:
```bash
uvicorn api_server:app --ssl-keyfile key.pem --ssl-certfile cert.pem
```

3. **Rate Limiting**:
```python
from slowapi import Limiter

limiter = Limiter(key_func=lambda: "global")

@app.post("/recognize/image")
@limiter.limit("10/minute")
async def recognize(...):
    ...
```

4. **Environment Variables**:
```bash
export MODEL_PATH=/secure/path/to/model.pth
export DATABASE_PATH=/secure/path/to/database.pkl
```

## 📱 Mobile Access

Access from phone/tablet on same network:

```bash
# Start with network access
streamlit run streamlit_app.py --server.address 0.0.0.0
```

Then access via: `http://YOUR_LAPTOP_IP:8501`

## 🎯 Use Cases

### 1. Smart Door/Access Control
- Camera at entrance
- Alerts when known person arrives
- Log all entries

### 2. Attendance System
- Student/employee check-in
- Automatic logging
- Unknown person alerts

### 3. Home Security
- Monitor who's at door
- Alert on unknown faces
- Integration with smart home

### 4. Event Management
- VIP recognition
- Guest check-in
- Restricted area access

## 📈 Next Steps

### Enhancements You Can Add

1. **Database Features**:
   - Edit person metadata
   - Bulk import/export
   - Search by name

2. **Recognition Features**:
   - Multiple face detection
   - Face tracking across frames
   - Emotion detection

3. **Logging**:
   - Save recognition events
   - Generate reports
   - Export to CSV/Excel

4. **Notifications**:
   - Email alerts
   - SMS notifications
   - Webhook integrations

5. **UI Improvements**:
   - Dark mode
   - Custom themes
   - Mobile-responsive design

## 🙏 Credits

Built with:
- **FastAPI** - Modern web framework
- **Streamlit** - Interactive UI framework
- **OpenCV** - Camera and image processing
- **PyTorch** - Deep learning backend

---

**Enjoy your real-time face recognition system!** 🚀