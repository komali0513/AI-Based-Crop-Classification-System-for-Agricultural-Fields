import cv2
import numpy as np
import os
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

class WeedDetectionSystem:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Weed Detection & Risk Analysis System")
        self.root.geometry("1200x850")
        self.root.configure(bg="#f0f0f0")

        # --- 1. CONFIGURATION ---
        self.CONFIG_PATH = "model_data/crop_weed.cfg"
        self.WEIGHTS_PATH = "model_data/crop_weed_detection.weights"
        self.CLASSES_PATH = "model_data/classes.txt" 
        
        # Load Class Labels
        if os.path.exists(self.CLASSES_PATH):
            with open(self.CLASSES_PATH, "r") as f:
                self.LABELS = [line.strip() for line in f.readlines()]
        else:
            messagebox.showerror("Error", f"Could not find {self.CLASSES_PATH}")
            self.LABELS = ["crop", "weed"] 

        # --- 2. LOAD YOLO NETWORK ---
        print("[INFO] Loading YOLO model...")
        try:
            self.net = cv2.dnn.readNetFromDarknet(self.CONFIG_PATH, self.WEIGHTS_PATH)
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            
            ln = self.net.getLayerNames()
            self.ln = [ln[i - 1] for i in self.net.getUnconnectedOutLayers()]
        except Exception as e:
            messagebox.showerror("Model Error", f"Failed to load YOLO: {e}")

        # --- 3. UI SETUP ---
        controls = tk.Frame(self.root, pady=15, bg="#f0f0f0")
        controls.pack()

        tk.Button(controls, text="📂 Select Image", command=lambda: self.start_media("image"), width=15).pack(side=tk.LEFT, padx=10)
        tk.Button(controls, text="🎬 Select Video", command=lambda: self.start_media("video"), width=15).pack(side=tk.LEFT, padx=10)
        self.btn_cam = tk.Button(controls, text="📷 Start Camera", command=self.toggle_camera, 
                                 bg="#1565c0", fg="white", width=15)
        self.btn_cam.pack(side=tk.LEFT, padx=10)

        # Display Area
        self.canvas = tk.Label(self.root, bg="black")
        self.canvas.pack(expand=True, fill=tk.BOTH, padx=20, pady=10)

        # Status Bar
        self.status = tk.Label(self.root, text="System Ready", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

        self.cap = None
        self.media_active = False

    def detect_objects(self, frame):
        """ YOLO detection with Smart Risk Analysis Display """
        (H, W) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (416, 416), swapRB=True, crop=False)
        self.net.setInput(blob)
        layerOutputs = self.net.forward(self.ln)

        boxes, confidences, classIDs = [], [], []

        for output in layerOutputs:
            for detection in output:
                scores = detection[5:]
                classID = np.argmax(scores)
                confidence = scores[classID]

                if confidence > 0.5:
                    box = detection[0:4] * np.array([W, H, W, H])
                    (centerX, centerY, width, height) = box.astype("int")
                    x, y = int(centerX - (width / 2)), int(centerY - (height / 2))
                    boxes.append([x, y, int(width), int(height)])
                    confidences.append(float(confidence))
                    classIDs.append(classID)

        idxs = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

        if len(idxs) > 0:
            for i in idxs.flatten():
                (x, y, w, h) = (boxes[i][0], boxes[i][1], boxes[i][2], boxes[i][3])
                label = self.LABELS[classIDs[i]].upper()
                is_weed = label.lower() == "weed"
                
                # Color: RED for WEED, GREEN for CROP
                color = (0, 0, 255) if is_weed else (0, 255, 0)
                
                # 1. Draw Bounding Box and Label
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_DUPLEX, 0.8, color, 2)

                # 2. DRAW IMPACT DATA (Only for Weeds)
                if is_weed:
                    impact_lines = [
                        "RISK IMPACT:",
                        "1. Nutrient Competition",
                        "2. Shading Effects",
                        "3. Pest/Disease Host",
                        "4. Harvest Interference"
                    ]
                    
                    # --- SMART POSITIONING LOGIC ---
                    # Check if there is enough space to the right (220px)
                    if x + w + 220 < W:
                        text_x = x + w + 10
                    # If not, check space to the left
                    elif x - 220 > 0:
                        text_x = x - 215
                    # If no space on either side, draw INSIDE the box
                    else:
                        text_x = x + 15

                    # Ensure Y doesn't go off the top or bottom
                    text_y = max(30, y + 25)
                    
                    # Draw a semi-transparent background box for readability
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (text_x - 5, text_y - 25), (text_x + 215, text_y + 115), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

                    # Draw each line of text
                    for line in impact_lines:
                        # Draw header in bright white, items in light gray
                        t_color = (255, 255, 255) if "RISK" in line else (220, 220, 220)
                        cv2.putText(frame, line, (text_x, text_y), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, t_color, 1, cv2.LINE_AA)
                        text_y += 25 
                
        return frame

    def start_media(self, mode):
        self.stop_media()
        file_path = filedialog.askopenfilename()
        if not file_path: return

        if mode == "image":
            frame = cv2.imread(file_path)
            if frame is not None:
                processed = self.detect_objects(frame)
                self.display_image(processed)
                self.status.config(text=f"Image Analyzed: {os.path.basename(file_path)}")
        else:
            self.cap = cv2.VideoCapture(file_path)
            self.media_active = True
            self.update_loop()

    def toggle_camera(self):
        if not self.media_active:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Camera not found.")
                return
            self.media_active = True
            self.btn_cam.config(text="Stop Camera", bg="#c62828")
            self.update_loop()
        else:
            self.stop_media()

    def stop_media(self):
        self.media_active = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.btn_cam.config(text="📷 Start Camera", bg="#1565c0")
        self.status.config(text="Stopped")

    def update_loop(self):
        if self.media_active and self.cap:
            ret, frame = self.cap.read()
            if ret:
                processed = self.detect_objects(frame)
                self.display_image(processed)
                self.root.after(10, self.update_loop)
            else:
                self.stop_media()

    def display_image(self, frame):
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_pil.thumbnail((900, 700))
        img_tk = ImageTk.PhotoImage(img_pil)
        self.canvas.config(image=img_tk)
        self.canvas.image = img_tk

if __name__ == "__main__":
    root = tk.Tk()
    app = WeedDetectionSystem(root)
    root.mainloop()