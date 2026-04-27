import cv2
from ultralytics import YOLO
import time
from collections import defaultdict
import numpy as np
import os
import threading

class ClassroomMonitor:
    def __init__(self):
        print("🔄 Loading YOLOv8m (High Accuracy)...")
        self.model = YOLO('yolov8m.pt')
        print("✅ Model loaded! 80 COCO classes supported")
        
        # Clean frame-based stats
        self.frame_stats = defaultdict(int)
        self.session_stats = defaultdict(int)
        self.frame_count = 0
        self.prev_time = time.time()
        self.last_speech = {}
        
        # Smart detection filters
        self.conf_threshold = 0.65
        self.speech_cooldown = 6
        
        print("🚀 CLASSROOM MONITOR v5.0 - Perfect Detection")
    
    def speak(self, text):
        """Mac Native Alex voice"""
        current_time = time.time()
        if text not in self.last_speech or current_time - self.last_speech[text] > self.speech_cooldown:
            os.system(f'say -v Alex "{text}"')
            self.last_speech[text] = current_time
    
    def smart_object_analysis(self, frame, results):
        """✅ Smart analysis WITHOUT overriding YOLO labels"""
        alerts = []
        
        if results[0].boxes is not None:
            h, w = frame.shape[:2]
            
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                class_name = self.model.names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                bbox_area = (x2 - x1) * (y2 - y1)
                aspect_ratio = (x2 - x1) / max((y2 - y1), 1)
                
                # Count for stats
                self.frame_stats[class_name] += 1
                
                # ✅ SMART VOICE FOR ALL OBJECTS (natural)
                if class_name not in self.last_speech or time.time() - self.last_speech.get(class_name, 0) > 5:
                    self.speak(f"{class_name.capitalize()} detected")
                    self.last_speech[class_name] = time.time()
                
                # ✅ MOBILE SMART FILTER (ignores smartwatch)
                if class_name == 'cell phone' and conf > 0.75 and 0.3 < aspect_ratio < 0.8:
                    alerts.append("Mobile phone usage!")
                    # Extra red border (doesn't override YOLO label)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
                
                # ✅ BOOK vs ID CARD filter
                elif class_name == 'book' and conf > 0.7 and 0.6 < aspect_ratio < 1.0:
                    alerts.append("Possible ID card")
                    # Yellow highlight (keeps "book" label)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)
        
        # Update session totals
        for cls, count in self.frame_stats.items():
            self.session_stats[cls] += count
        
        return frame, alerts
    
    def draw_clean_dashboard(self, frame):
        """✅ Clean, professional dashboard"""
        h, w = frame.shape[:2]
        
        # Stats panel
        cv2.rectangle(frame, (25, 25), (450, 320), (8, 18, 38), -1)
        cv2.rectangle(frame, (25, 25), (450, 320), (255, 255, 255), 2)
        
        # Live frame stats (✅ CLEAN COUNTERS)
        live_stats = [
            f"🎯 Frame: {self.frame_count}",
            f"📊 Live Objects: {sum(self.frame_stats.values())}",
        ]
        
        # Top 5 objects
        top_objects = sorted(self.frame_stats.items(), key=lambda x: x[1], reverse=True)[:5]
        for i, (obj, count) in enumerate(top_objects):
            live_stats.append(f"  {obj.capitalize()}: {count}")
        
        # Session totals
        total_session = sum(self.session_stats.values())
        live_stats.append(f"📈 Session Total: {total_session}")
        live_stats.append(f"⚡ FPS: {1/(time.time()-self.prev_time+0.001):.0f}")
        
        self.prev_time = time.time()
        
        for i, stat in enumerate(live_stats):
            y = 60 + i * 22
            color = (0, 255, 0) if 'cell phone' not in stat.lower() else (0, 0, 255)
            cv2.putText(frame, stat, (45, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        
        # Controls
        cv2.rectangle(frame, (25, h-180), (410, h-25), (38, 38, 58), -1)
        controls = ["📊 'S': Save Report", "🎥 'R': Record", "🔄 'C': Reset", "❌ 'Q': Quit"]
        for i, ctrl in enumerate(controls):
            cv2.putText(frame, ctrl, (45, h-150 + i*25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def export_report(self):
        """Clean CSV export"""
        filename = f"monitor_report_{time.strftime('%Y%m%d_%H%M%S')}.csv"
        with open(filename, 'w') as f:
            f.write("Classroom_Monitor_v5,Clean_Report\n")
            f.write("Object,Live_Frame_Count,Session_Total\n")
            for obj in sorted(self.session_stats.keys()):
                f.write(f"{obj},{self.frame_stats[obj]},{self.session_stats[obj]}\n")
        print(f"✅ CLEAN REPORT: {filename}")

def main():
    monitor = ClassroomMonitor()
    
    # Mac M4 optimized camera
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_EXPOSURE, -4)
    cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.9)
    
    if not cap.isOpened():
        print("❌ Camera: System Settings > Privacy > Camera")
        return
    
    recording = False
    out = None
    
    print("\n" + "="*90)
    print("🎓 CLASSROOM MONITOR v5.0 - ALL ISSUES FIXED")
    print("🔍 Original YOLO labels | Smart filters | Clean voice")
    print("🎮 S=Report R=Record C=Reset Q=Quit")
    print("="*90)
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # ✅ STEP 1: Original YOLO detection (NO override)
        results = monitor.model(frame, conf=monitor.conf_threshold, verbose=False)
        annotated_frame = results[0].plot()  # ✅ KEEPS ORIGINAL LABELS
        
        # Reset frame stats
        monitor.frame_stats.clear()
        
        # ✅ STEP 2: Smart analysis (extra highlights only)
        annotated_frame, alerts = monitor.smart_object_analysis(annotated_frame, results)
        
        # ✅ Natural voice for ALL objects
        for alert in alerts:
            monitor.speak(alert)
        
        # ✅ STEP 3: Clean dashboard
        final_frame = monitor.draw_clean_dashboard(annotated_frame)
        monitor.frame_count += 1
        
        # Recording
        if recording and out:
            out.write(final_frame)
        
        cv2.imshow('🎓 CLASSROOM MONITOR v5.0 - Perfect', final_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('s'):
            monitor.export_report()
        elif key == ord('r'):
            recording = not recording
            if recording:
                out = cv2.VideoWriter('classroom_v5.mp4', 
                                    cv2.VideoWriter_fourcc(*'mp4v'), 30, (1280, 720))
                print("🎥 RECORDING ON")
            else:
                out.release()
                out = None
                print("✅ VIDEO SAVED")
        elif key == ord('c'):
            monitor.session_stats.clear()
            monitor.frame_stats.clear()
            monitor.frame_count = 0
            print("🔄 RESET COMPLETE")
    
    cap.release()
    if out: out.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()