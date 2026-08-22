"""
坐姿體前彎影片分析工具
========================
功能：
  1. 用 MediaPipe Pose 找出「最大前彎」的判定幀
  2. 用 MediaPipe Hands 精準定位指尖位置（比通用姿態模型準確很多）
  3. 自動偵測畫面中量尺的位置與滑塊(pointer)位置，計算 px/cm 比例
  4. 換算出預測成績(cm)
  5. 檢查判定幀附近的膝蓋角度，判斷姿勢是否符合「膝蓋打直」的測驗規則

注意：
  這個版本的「成績換算」仍然依賴畫面中看得到量尺(用來自動校正 px/cm)。
  這是為了讓你能先用手邊现有的量尺影片驗證整套流程的準確度。
  之後如果要做成「不需要量尺」的正式產品，px/cm 校正的部分需要換成
  「手機擺放引導 + 預先校正好的固定轉換公式」（我們前面討論過的方案）。

使用方式：
  python sit_reach_analyze.py <影片路徑> [選項]

範例：
  python sit_reach_analyze.py my_video.MOV
  python sit_reach_analyze.py my_video.MOV --gt-cm 25 --output-dir ./results
  python sit_reach_analyze.py my_video.MOV --ruler-roi 150,660,750,800 --pointer-roi 300,650,750,800

如果自動偵測量尺/滑塊失敗，可以用 --ruler-roi 和 --pointer-roi 手動指定搜尋範圍
(格式: x1,y1,x2,y2，是畫面中一個大概框住量尺/滑塊的矩形框，數值抓寬鬆一點沒關係)
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    print("錯誤：找不到 mediapipe。請先執行：pip install mediapipe==0.10.14")
    sys.exit(1)

mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands

# ============================================================
# 參數設定（可依實際情況調整）
# ============================================================
PX_PER_CM_FALLBACK = 14.0     # 當無法自動量出刻度間距時的預設比例
KNEE_WINDOW = 12              # 判定幀前後各檢查幾幀來算膝蓋角度（增加穩健度）
KNEE_VIS_THRESHOLD = 0.6      # 關鍵點可見度低於此值就不採信
KNEE_STRAIGHT_DEG = 175       # 膝蓋角度 >= 這個值才算「打直」
KNEE_WARNING_DEG = 165        # 165~175 之間算「邊緣，建議複核」；< 165算「彎曲」


# ============================================================
# Step 1: 姿態與手部關鍵點擷取
# ============================================================
def extract_pose_and_hands(video_path):
    """跑過整支影片，回傳每一幀的 pose landmarks 與 hand landmarks"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟影片：{video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    pose = mp_pose.Pose(static_image_mode=False, model_complexity=1,
                         min_detection_confidence=0.5, min_tracking_confidence=0.5)
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                            min_detection_confidence=0.4, min_tracking_confidence=0.4)

    pose_records = []
    hand_records = []
    frame_idx = 0

    print(f"分析影片中... 共 {total} 幀 ({w}x{h} @ {fps:.1f}fps)")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # --- Pose ---
        pose_result = pose.process(rgb)
        if pose_result.pose_landmarks:
            lm = pose_result.pose_landmarks.landmark
            def pt(i):
                return (lm[i].x * w, lm[i].y * h, lm[i].visibility)
            pose_records.append({
                "frame": frame_idx,
                "left_wrist": pt(15), "right_wrist": pt(16),
                "left_index": pt(19), "right_index": pt(20),
                "left_shoulder": pt(11), "right_shoulder": pt(12),
                "left_hip": pt(23), "right_hip": pt(24),
                "left_knee": pt(25), "right_knee": pt(26),
                "left_ankle": pt(27), "right_ankle": pt(28),
                "left_foot_index": pt(31), "right_foot_index": pt(32),
                "left_heel": pt(29), "right_heel": pt(30),
            })

        # --- Hands ---
        hand_result = hands.process(rgb)
        hlist = []
        if hand_result.multi_hand_landmarks:
            for hand_lm, handedness in zip(hand_result.multi_hand_landmarks,
                                            hand_result.multi_handedness):
                lm = hand_lm.landmark
                label = handedness.classification[0].label
                score = handedness.classification[0].score
                pts = {i: [lm[i].x * w, lm[i].y * h] for i in range(21)}
                hlist.append({"label": label, "score": score, "landmarks": pts})
        hand_records.append({"frame": frame_idx, "hands": hlist})

        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"  ... {frame_idx}/{total}")

    cap.release()
    pose.close()
    hands.close()

    return {
        "fps": fps, "width": w, "height": h, "total_frames": total,
        "pose_records": pose_records, "hand_records": hand_records,
    }


# ============================================================
# Step 2: 找出「最大前彎」的判定幀
# ============================================================
def find_best_reach_frame(data):
    """用 hip->ankle 軸向的投影值，找出手伸最遠、且訊號穩定的那一幀"""
    feats = []
    for r in data["pose_records"]:
        hip = np.array([(r["left_hip"][0] + r["right_hip"][0]) / 2,
                         (r["left_hip"][1] + r["right_hip"][1]) / 2])
        ankle = np.array([(r["left_ankle"][0] + r["right_ankle"][0]) / 2,
                           (r["left_ankle"][1] + r["right_ankle"][1]) / 2])
        idx_l, idx_r = np.array(r["left_index"][:2]), np.array(r["right_index"][:2])
        vis_l, vis_r = r["left_index"][2], r["right_index"][2]
        if vis_l > 0.3 and vis_r > 0.3:
            fingertip = (idx_l + idx_r) / 2
        elif vis_l > vis_r:
            fingertip = idx_l
        else:
            fingertip = idx_r

        axis = ankle - hip
        axis_len = np.linalg.norm(axis)
        if axis_len < 1e-3:
            continue
        proj = np.dot(fingertip - hip, axis / axis_len) / axis_len
        feats.append((r["frame"], proj))

    if not feats:
        raise RuntimeError("沒有偵測到有效的姿態資料，請確認影片中人物清晰可見")

    frames_ = np.array([f for f, _ in feats])
    projs_ = np.array([p for _, p in feats])
    k = 3
    smoothed = np.convolve(projs_, np.ones(k) / k, mode="same")
    best_idx = int(np.argmax(smoothed))
    return int(frames_[best_idx])


# ============================================================
# Step 3: 自動偵測量尺與滑塊（僅用於「有量尺畫面」的驗證情境）
# ============================================================
def detect_ruler_and_pointer(frame):
    """全畫面搜尋深藍色量尺(取最大連通區域) + 量尺範圍內的黃色滑塊"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, (90, 40, 40), (140, 255, 180))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blue_mask, connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.max() < 500:
        return None
    largest = int(np.argmax(areas)) + 1
    ruler_mask = (labels == largest).astype(np.uint8)
    ys, xs = np.where(ruler_mask > 0)
    pts = np.column_stack([xs, ys]).astype(np.float32)
    mean, eigvec = cv2.PCACompute(pts, mean=None)[:2]
    mean, axis = mean[0], eigvec[0]

    x1, x2 = max(0, xs.min() - 40), xs.max() + 40
    y1, y2 = max(0, ys.min() - 40), ys.max() + 40
    yellow_mask = cv2.inRange(hsv, (15, 80, 120), (35, 255, 255))
    roi_mask = np.zeros_like(yellow_mask)
    roi_mask[y1:y2, x1:x2] = 1
    yroi = yellow_mask * roi_mask
    ys2, xs2 = np.where(yroi > 0)
    pointer = np.array([xs2.mean(), ys2.mean()]) if len(xs2) >= 5 else None

    # 量出刻度間距(px/cm)：找量尺內白色刻度線的週期性間距
    kernel = np.ones((15, 15), np.uint8)
    strip = cv2.dilate(ruler_mask, kernel)
    white_mask = cv2.inRange(frame, (150, 150, 150), (255, 255, 255))
    tick_mask = cv2.bitwise_and(white_mask, white_mask, mask=strip)
    tys, txs = np.where(tick_mask > 0)
    px_per_cm = None
    if len(txs) > 50:
        proj = np.sort((np.column_stack([txs, tys]).astype(np.float32) - mean) @ axis)
        diffs = np.diff(proj)
        diffs = diffs[(diffs > 2) & (diffs < 30)]
        if len(diffs) > 10:
            px_per_cm = float(np.median(diffs))

    return {"mean": mean, "axis": axis, "pointer": pointer, "px_per_cm": px_per_cm}


# ============================================================
# Step 4: 找最接近滑塊(或畫面中心)的指尖
# ============================================================
def get_fingertip_near(hand_records, frame_idx, ref_point, window=20):
    best, best_dist, best_landmarks = None, 1e9, None
    for rec in hand_records:
        if abs(rec["frame"] - frame_idx) > window:
            continue
        for h in rec["hands"]:
            tip = np.array(h["landmarks"][8])  # 食指指尖
            dist = np.linalg.norm(tip - ref_point)
            if dist < best_dist:
                best_dist = dist
                best = (rec["frame"], tip)
                best_landmarks = h["landmarks"]
    return (best[0], best[1], best_landmarks) if best else None


# ============================================================
# Step 5: 膝蓋角度檢查
# ============================================================
def angle_at_knee(hip, knee, ankle):
    v1, v2 = np.array(hip) - np.array(knee), np.array(ankle) - np.array(knee)
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-3 or n2 < 1e-3:
        return None
    cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)
    return float(np.degrees(np.arccos(cos_a)))


def check_knee_posture(pose_records, center_frame, window=KNEE_WINDOW):
    knee_angles = {"left": [], "right": []}
    for rec in pose_records:
        if abs(rec["frame"] - center_frame) > window:
            continue
        for side in ["left", "right"]:
            hip, knee, ankle = rec[f"{side}_hip"], rec[f"{side}_knee"], rec[f"{side}_ankle"]
            vis = min(hip[2], knee[2], ankle[2])
            if vis < KNEE_VIS_THRESHOLD:
                continue
            a = angle_at_knee(hip[:2], knee[:2], ankle[:2])
            if a is not None:
                knee_angles[side].append(a)

    med_angles = [np.median(v) for v in knee_angles.values() if len(v) >= 3]
    if not med_angles:
        return {"status": "無法判斷(可見度不足，建議重拍或調整角度)", "angle": None}

    worst = min(med_angles)
    if worst >= KNEE_STRAIGHT_DEG:
        status = "OK：膝蓋打直，符合測驗姿勢"
    elif worst >= KNEE_WARNING_DEG:
        status = "邊緣案例：建議人工複核"
    else:
        status = "判定膝蓋彎曲：不建議列入正式成績"
    return {"status": status, "angle": round(worst, 1)}


# ============================================================
# Step 6: 產生標註畫面(demo用)
# ============================================================
def draw_hand_skeleton(img, landmarks, color=(0, 255, 180)):
    connections = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
                   (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
                   (13,17),(17,18),(18,19),(19,20),(0,17)]
    pts = {i: (int(landmarks[i][0]), int(landmarks[i][1])) for i in range(21)}
    for a, b in connections:
        cv2.line(img, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for p in pts.values():
        cv2.circle(img, p, 3, (255, 255, 255), -1, cv2.LINE_AA)


def make_demo_image(video_path, frame_idx, fingertip, pred_cm, knee_info, out_path, hand_landmarks=None):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return

    if hand_landmarks is not None:
        draw_hand_skeleton(frame, hand_landmarks)
    cv2.circle(frame, (int(fingertip[0]), int(fingertip[1])), 10, (0, 140, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (int(fingertip[0]), int(fingertip[1])), 14, (255, 255, 255), 2, cv2.LINE_AA)

    overlay = frame.copy()
    cv2.rectangle(overlay, (30, 30), (620, 200), (20, 20, 20), -1)
    frame = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)
    cv2.putText(frame, "AI Sit-and-Reach", (55, 75), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Predicted: {pred_cm:.1f} cm" if pred_cm is not None else "Predicted: N/A",
                (55, 120), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 220, 255), 2, cv2.LINE_AA)
    knee_text = f"Knee: {knee_info['angle']}deg" if knee_info["angle"] else "Knee: N/A"
    cv2.putText(frame, knee_text, (55, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(frame, knee_info["status"], (55, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 220, 150), 1, cv2.LINE_AA)

    cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])


# ============================================================
# 主流程
# ============================================================
def parse_roi(s):
    if s is None:
        return None
    parts = [int(x) for x in s.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI 格式應為 x1,y1,x2,y2")
    return tuple(parts)


def main():
    parser = argparse.ArgumentParser(description="坐姿體前彎影片分析工具")
    parser.add_argument("video", help="影片路徑")
    parser.add_argument("--gt-cm", type=float, default=None, help="真實測量成績(cm)，用於比對誤差(選填)")
    parser.add_argument("--output-dir", default="./sit_reach_output", help="輸出資料夾")
    parser.add_argument("--ruler-roi", type=str, default=None, help="手動指定量尺搜尋範圍 x1,y1,x2,y2")
    parser.add_argument("--pointer-roi", type=str, default=None, help="手動指定滑塊搜尋範圍 x1,y1,x2,y2")
    parser.add_argument("--px-per-cm", type=float, default=None, help="手動指定 px/cm 比例(跳過自動偵測)")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"錯誤：找不到影片檔案 {video_path}")
        sys.exit(1)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1+2: 擷取關鍵點 + 找判定幀
    data = extract_pose_and_hands(video_path)
    best_frame = find_best_reach_frame(data)
    print(f"\n判定幀：第 {best_frame} 幀")

    # Step 3: 量尺/滑塊偵測 (用於成績換算；若偵測不到會跳過成績計算，只做姿勢檢查)
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, best_frame)
    ret, frame_img = cap.read()
    cap.release()

    ruler_info = None
    if args.ruler_roi:
        roi = parse_roi(args.ruler_roi)
        hsv = cv2.cvtColor(frame_img, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(hsv, (90, 40, 40), (140, 255, 180))
        roi_mask = np.zeros_like(blue_mask)
        roi_mask[roi[1]:roi[3], roi[0]:roi[2]] = 1
        blue_mask = blue_mask * roi_mask
        ys, xs = np.where(blue_mask > 0)
        if len(xs) > 100:
            pts = np.column_stack([xs, ys]).astype(np.float32)
            mean, eigvec = cv2.PCACompute(pts, mean=None)[:2]
            ruler_info = {"mean": mean[0], "axis": eigvec[0], "pointer": None, "px_per_cm": None}
    if ruler_info is None:
        ruler_info = detect_ruler_and_pointer(frame_img)

    pointer = None
    if args.pointer_roi:
        roi = parse_roi(args.pointer_roi)
        hsv = cv2.cvtColor(frame_img, cv2.COLOR_BGR2HSV)
        yellow_mask = cv2.inRange(hsv, (15, 80, 120), (35, 255, 255))
        roi_mask = np.zeros_like(yellow_mask)
        roi_mask[roi[1]:roi[3], roi[0]:roi[2]] = 1
        ym = yellow_mask * roi_mask
        ys, xs = np.where(ym > 0)
        if len(xs) >= 5:
            pointer = np.array([xs.mean(), ys.mean()])
    elif ruler_info:
        pointer = ruler_info.get("pointer")

    px_per_cm = args.px_per_cm or (ruler_info.get("px_per_cm") if ruler_info else None) or PX_PER_CM_FALLBACK

    pred_cm = None
    if ruler_info is not None and pointer is not None and args.gt_cm is not None:
        result = get_fingertip_near(data["hand_records"], best_frame, pointer, window=20)
        if result:
            fframe, tip, _ = result
            mean, axis = ruler_info["mean"], ruler_info["axis"]
            proj_pointer = np.dot(pointer - mean, axis)
            proj_finger = np.dot(tip - mean, axis)
            delta_cm = (proj_finger - proj_pointer) / px_per_cm
            pred_cm = args.gt_cm + delta_cm
            print(f"預測成績：{pred_cm:.1f} cm (真實值 {args.gt_cm} cm，誤差 {pred_cm - args.gt_cm:+.2f} cm)")
    else:
        print("提示：沒有量尺/滑塊資訊或未提供 --gt-cm，跳過成績換算，僅執行姿勢檢查")

    # 找一個用於畫demo/膝蓋檢查錨點的指尖幀 (若前面沒找到，就近用畫面中心當參考點)
    ref_point = pointer if pointer is not None else np.array([data["width"]/2, data["height"]/2])
    result = get_fingertip_near(data["hand_records"], best_frame, ref_point, window=20)
    if result:
        fframe, tip, hand_landmarks = result
    else:
        fframe, tip, hand_landmarks = best_frame, np.array([data["width"]/2, data["height"]/2]), None

    # Step 5: 膝蓋角度檢查
    knee_info = check_knee_posture(data["pose_records"], fframe)
    print(f"膝蓋角度檢查：{knee_info['status']}"
          + (f" (角度 {knee_info['angle']}°)" if knee_info["angle"] else ""))

    # Step 6: 輸出demo圖與報告
    demo_path = out_dir / f"{video_path.stem}_demo.jpg"
    make_demo_image(video_path, fframe, tip, pred_cm, knee_info, demo_path, hand_landmarks=hand_landmarks)
    print(f"\nDemo 圖已輸出：{demo_path}")

    report = {
        "video": str(video_path),
        "best_frame": best_frame,
        "fingertip_frame": fframe,
        "predicted_cm": pred_cm,
        "ground_truth_cm": args.gt_cm,
        "px_per_cm_used": px_per_cm,
        "knee_check": knee_info,
    }
    report_path = out_dir / f"{video_path.stem}_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"分析報告已輸出：{report_path}")


if __name__ == "__main__":
    main()
