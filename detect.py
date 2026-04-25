import cv2
import math
import os
from ultralytics import YOLO


def run_detection(video_path):

    # ----------------------------
    # SETTINGS
    # ----------------------------
    MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "yolov8s.pt")
    VEHICLE_CLASSES = [2, 3, 5, 7]
    FPS_DEFAULT = 30

    # LOWERED THRESHOLDS FOR LOW RES CCTV
    MIN_IOU = 0.05
    MAX_CENTER_DISTANCE = 200
    MIN_SPEED_SUM = 3
    MIN_DIRECTION_DIFF = 1
    MIN_STABLE_FRAMES = 3

    # SPEED SETTINGS
    FRAME_SKIP = 3          # process every 3rd frame
    MOTION_THRESHOLD = 500  # minimum pixels changed to count as motion

    # ----------------------------
    # LOAD MODEL
    # ----------------------------
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": "Video not found"}

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        fps = FPS_DEFAULT

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps
    print(f"Video: {total_frames} frames | {duration_sec:.1f} sec | {fps} fps")

    cv2.namedWindow("CrashVisionAI", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("CrashVisionAI", 1280, 720)

    # ----------------------------
    # STORAGE
    # ----------------------------
    prev_center = {}
    pair_memory = {}
    prev_frame = None

    accidents = []
    confirmed_pairs = set()

    # ----------------------------
    # HELPER FUNCTIONS
    # ----------------------------
    def has_motion(prev_f, curr_f, threshold):
        if prev_f is None:
            return True
        diff = cv2.absdiff(prev_f, curr_f)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
        return cv2.countNonZero(thresh) > threshold

    def get_center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def get_distance(p1, p2):
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def get_iou(boxA, boxB):
        ax1, ay1, ax2, ay2 = boxA
        bx1, by1, bx2, by2 = boxB
        xA = max(ax1, bx1)
        yA = max(ay1, by1)
        xB = min(ax2, bx2)
        yB = min(ay2, by2)
        interW = max(0, xB - xA)
        interH = max(0, yB - yA)
        inter = interW * interH
        areaA = (ax2 - ax1) * (ay2 - ay1)
        areaB = (bx2 - bx1) * (by2 - by1)
        union = areaA + areaB - inter
        if union == 0:
            return 0
        return inter / union

    def get_severity(speed_sum, iou_score):
        if speed_sum > 25 or iou_score > 0.4:
            return "HIGH", 94
        elif speed_sum > 15 or iou_score > 0.25:
            return "MEDIUM", 88
        else:
            return "LOW", 80

    # ----------------------------
    # MAIN LOOP
    # ----------------------------
    frame_no = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_no += 1
        sec = frame_no / fps

        # FRAME SKIP - only process every Nth frame
        if frame_no % FRAME_SKIP != 0:
            continue

        # SMART RESIZE - upscale small videos, keep large ones at 1280
        h, w = frame.shape[:2]
        if w < 640:
            frame = cv2.resize(frame, (640, 480))
        else:
            frame = cv2.resize(frame, (1280, 720))

        # MOTION FILTER - skip frames with no movement
        if not has_motion(prev_frame, frame, MOTION_THRESHOLD):
            prev_frame = frame.copy()
            cv2.imshow("CrashVisionAI", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
            continue

        prev_frame = frame.copy()

        # PROGRESS in terminal
        progress = (frame_no / total_frames) * 100
        print(f"\rProgress: {progress:.1f}% | Crashes found: {len(accidents)}", end="")

        results = model.track(
            frame,
            persist=True,
            tracker="botsort.yaml",
            verbose=False
        )

        vehicles = []

        for r in results:
            if r.boxes.id is None:
                continue

            boxes = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.cpu().numpy().astype(int)
            classes = r.boxes.cls.cpu().numpy().astype(int)

            for box, obj_id, cls in zip(boxes, ids, classes):
                if cls not in VEHICLE_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, box)
                box_now = (x1, y1, x2, y2)
                c = get_center(box_now)

                spd = 0
                vx, vy = 0, 0

                if obj_id in prev_center:
                    old = prev_center[obj_id]
                    spd = get_distance(c, old)
                    if spd > 120:
                        spd = 0
                    vx = c[0] - old[0]
                    vy = c[1] - old[1]

                prev_center[obj_id] = c

                vehicles.append({
                    "id": obj_id,
                    "box": box_now,
                    "center": c,
                    "speed": spd,
                    "vector": (vx, vy)
                })

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"ID:{obj_id} s:{int(spd)}",
                            (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 255, 0), 1)

        # ----------------------------
        # COLLISION CHECK
        # ----------------------------
        for i in range(len(vehicles)):
            for j in range(i + 1, len(vehicles)):
                a = vehicles[i]
                b = vehicles[j]
                pair = tuple(sorted((a["id"], b["id"])))

                iou_score = get_iou(a["box"], b["box"])
                dist = get_distance(a["center"], b["center"])
                speed_sum = a["speed"] + b["speed"]

                avx, avy = a["vector"]
                bvx, bvy = b["vector"]
                direction_diff = math.sqrt((avx - bvx)**2 + (avy - bvy)**2)

                # SAME DIRECTION FILTER
                dot = (avx * bvx) + (avy * bvy)
                mag_a = math.sqrt(avx**2 + avy**2) + 0.001
                mag_b = math.sqrt(bvx**2 + bvy**2) + 0.001
                cos_angle = dot / (mag_a * mag_b)
                if cos_angle > 0.8:
                    pair_memory[pair] = 0
                    continue

                if (
                    iou_score > MIN_IOU and
                    dist < MAX_CENTER_DISTANCE and
                    speed_sum > MIN_SPEED_SUM and
                    direction_diff > MIN_DIRECTION_DIFF
                ):
                    pair_memory[pair] = pair_memory.get(pair, 0) + 1

                    if pair_memory[pair] >= MIN_STABLE_FRAMES and pair not in confirmed_pairs:
                        confirmed_pairs.add(pair)
                        mins = int(sec // 60)
                        secs = int(sec % 60)
                        timestamp = f"{mins:02}:{secs:02}"
                        severity, confidence = get_severity(speed_sum, iou_score)

                        accidents.append({
                            "pair": pair,
                            "timestamp": timestamp,
                            "severity": severity,
                            "confidence": confidence
                        })
                        print(f"\n🚨 Crash detected! Vehicles {pair} at {timestamp} | {severity} | {confidence}%")
                else:
                    pair_memory[pair] = 0

        # ----------------------------
        # DISPLAY
        # ----------------------------
        if accidents:
            cv2.rectangle(frame, (0, 0),
                          (frame.shape[1], frame.shape[0]),
                          (0, 0, 255), 6)

            for idx, acc in enumerate(accidents):
                y_pos = 30 + (idx * 40)
                cv2.putText(frame,
                            f"CRASH {idx+1}: {acc['severity']} | {acc['confidence']}% | {acc['timestamp']}",
                            (10, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 0, 255), 2)

        cv2.imshow("CrashVisionAI", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    # ----------------------------
    # CLEANUP
    # ----------------------------
    cap.release()
    cv2.destroyAllWindows()

    # ----------------------------
    # FINAL REPORT
    # ----------------------------
    print("\n\n======================")
    print("CrashVisionAI Report")
    print("======================")

    if accidents:
        print(f"Total Crashes Found: {len(accidents)}")
        for i, acc in enumerate(accidents):
            print(f"\nCrash {i+1}:")
            print(f"  Severity   : {acc['severity']}")
            print(f"  Confidence : {acc['confidence']}%")
            print(f"  Timestamp  : {acc['timestamp']}")
            print(f"  Vehicles   : {acc['pair']}")
    else:
        print("Accident Detected : NO")

    return {
        "accident_detected": len(accidents) > 0,
        "total_crashes": len(accidents),
        "accidents": accidents,
        "severity": accidents[0]["severity"] if accidents else "N/A",
        "confidence": accidents[0]["confidence"] if accidents else 0,
        "timestamp": accidents[0]["timestamp"] if accidents else "00:00",
        "vehicles": str(accidents[0]["pair"]) if accidents else None
    }


if __name__ == "__main__":
    result = run_detection(r"C:\Users\shivam\OneDrive\Desktop\CrashVisionAI\videos\test.mp4")
    print(result)