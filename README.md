# AI Video Analytics Dashboard

This project is an interactive dashboard for video analysis using Python, Streamlit, OpenCV, and YOLOv8 object detection.  
Users can:

- Upload videos (.mp4, .mov, .avi)  
- View video metadata: resolution, FPS, total frames  
- Preview the first frame of the video  
- Run AI-based object detection (YOLOv8)  
- Export detection results to a CSV file  

---

## Technologies

- Python  
- Streamlit (web interface)  
- OpenCV (video processing)  
- YOLOv8 (object detection)  
- Pandas (data handling)  

---

## How to Use

Clone the repository:

```bash
git clone https://github.com/SEU-USUARIO/ai-video-dashboard.git
cd ai-video-dashboard

Install dependencies:

python -m pip install -r requirements.txt

Run the dashboard:

streamlit run app.py

Your browser will open the interactive dashboard.

Project Structure
ai-video-dashboard/
│
├── app.py           # Main dashboard code
├── requirements.txt # Python dependencies
├── results.csv      # Generated detection results
└── yolov8n.pt       # Pre-trained YOLOv8 model
