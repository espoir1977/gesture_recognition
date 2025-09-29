import cv2
import mediapipe
from flatbuffers.flexbuffers import Sized
from mediapipe.framework.formats import landmark_pb2
import numpy
from PIL import Image, ImageDraw, ImageFont
import math

HANDS_MIX = 4

# BGR
YELLOW_COLOR = (0, 255, 255)
VIOLET_COLOR = (226, 43, 138)
RED_COLOR = (0, 0, 255)

def cv2ImgAddText(img, text, pos, textColor = (0, 255, 0), textSize = 20, fontPath = "msyh.ttc"):
    """
    在OpenCV图像上添加中文文字

    :param img: OpenCV格式的图像 (numpy.ndarray)
    :param text: 显示的文字 (str)
    :param pos: 文字左上角坐标 (x, y)，tuple类型
    :param textColor: 字体颜色 (B, G, R)，默认红色
    :param textSize: 字体大小
    :param fontPath: 字体路径，默认微软雅黑（msyh.ttc）
    :return: 带文字的图像 (numpy.ndarray)
    """
    if isinstance(img, numpy.ndarray):  # OpenCV图像转PIL格式
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    fontStyle = ImageFont.truetype(fontPath, textSize, encoding="utf-8")
    draw.text(pos, text, textColor, font=fontStyle)
    return cv2.cvtColor(numpy.asarray(img), cv2.COLOR_RGB2BGR)

GESTURE_dict = {"None" : ("未知", 0), "Closed_Fist" : ("握紧拳头", 1), "Pointing_Up" : ("向上指", 2), "Open_Palm" : ("张开手掌", 3), "Thumb_Down" : ("倒赞", 4), "Thumb_Up" : ("赞", 5), "Victory" : ("胜利", 6), "ILoveYou" : ("I Love You", 7)}

cap = cv2.VideoCapture(0)

model_path = 'D:/mediapipe_Gesture_Recognition/gesture_recognizer.task'

BaseOptions = mediapipe.tasks.BaseOptions
GestureRecognizer = mediapipe.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mediapipe.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mediapipe.tasks.vision.RunningMode

options = GestureRecognizerOptions(
    base_options = BaseOptions(model_asset_path = model_path),
    running_mode = VisionRunningMode.IMAGE, num_hands = HANDS_MIX)
recognizer = GestureRecognizer.create_from_options(options)

# Hands = mediapipe.solutions.hands.Hands(max_num_hands = HANDS_MIX)
Draw = mediapipe.solutions.drawing_utils

# 创建绘画板
ret, frame = cap.read()
Drawing_board = numpy.zeros_like(frame)
# Drawing_board = numpy.zeros((frame.shape[0] * 2, frame.shape[1] * 2, frame.shape[2]), dtype = numpy.uint8)
# 绘画，清空 标志位
Draw_board_flag = False
Draw_board_clear = False
# 手部轨迹表
tracked_hands = list()

while cv2.waitKey(1) != 27:
    ret, frame = cap.read()
    # frame = cv2.pyrUp(frame, frame)
    frame = cv2.flip(frame, 1)
    frame_RGB = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mediapipe_image = mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=frame_RGB)

    # result_Hands = Hands.process(frame_RGB)
    gesture_recognition_result = recognizer.recognize(mediapipe_image)

    # if result_Hands.multi_hand_landmarks:
    #     i = 1
    #     for hands_landmarks, handedness, gesture in zip(result_Hands.multi_hand_landmarks, result_Hands.multi_handedness, gesture_recognition_result.gestures):
    #         Draw.draw_landmarks(frame, hands_landmarks, mediapipe.solutions.hands.HAND_CONNECTIONS)
    #
    #         cv2.putText(frame, f"{handedness.classification[0].label}{i} ({handedness.classification[0].score:.2f})",
    #                     (int(hands_landmarks.landmark[0].x * frame.shape[1]), int(hands_landmarks.landmark[0].y * frame.shape[0])),
    #                     cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
    #         cv2.putText(frame, f"{gesture[0].category_name}{i} ({gesture[0].score:.2f})",
    #                     (int(hands_landmarks.landmark[12].x * frame.shape[1]), int(hands_landmarks.landmark[12].y * frame.shape[0])),
    #                     cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
    #         i += 1

    if gesture_recognition_result.hand_landmarks is not None:
        # 将手部轨迹表全部设置为未更新
        for hand_update in tracked_hands:
            hand_update["update"] = False
        # 获取手部（手势，地标，手性）信息
        for i, (gesture, hands_landmarks, handedness) in enumerate(zip(gesture_recognition_result.gestures, gesture_recognition_result.hand_landmarks, gesture_recognition_result.handedness)):
            # 把 Python 的 NormalizedLandmark 转成 protobuf 对象
            landmark_list = landmark_pb2.NormalizedLandmarkList()
            for lm in hands_landmarks:
                landmark = landmark_pb2.NormalizedLandmark(
                    x=lm.x, y=lm.y, z=lm.z
                )
                landmark_list.landmark.append(landmark)
            # 绘制手部关键点
            Draw.draw_landmarks(frame, landmark_list, mediapipe.solutions.hands.HAND_CONNECTIONS,
                                landmark_drawing_spec = Draw.DrawingSpec(color = VIOLET_COLOR))
            # 绘制手性信息（Left or Right）
            cv2.putText(frame, f"{handedness[0].category_name} ({handedness[0].score:.2f})",
                        (int(hands_landmarks[0].x * frame.shape[1]), int(hands_landmarks[0].y * frame.shape[0])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
            # 绘制手势信息
            frame = cv2ImgAddText(frame, f"{GESTURE_dict[gesture[0].category_name][0]} ({gesture[0].score:.2f})",
                                  (int(hands_landmarks[17].x * frame.shape[1]), int(hands_landmarks[17].y * frame.shape[0])))

            # 绘画，清空 标志位
            if gesture[0].category_name == "Pointing_Up":
                Draw_board_flag = True
                Draw_board_clear = False
            elif gesture[0].category_name == "Closed_Fist":
                Draw_board_flag = False
                Draw_board_clear = True
            elif 2 < GESTURE_dict[gesture[0].category_name][1] <= 7:
                Draw_board_flag = False
                Draw_board_clear = False
            else:       # "None"
                pass

            # 清空
            if Draw_board_clear:
                Drawing_board = numpy.zeros(frame.shape, dtype = numpy.uint8)
            else:
                # 绘画
                if Draw_board_flag:
                    hands_message_flag = False
                    # 遍历手部轨迹表的每个信息
                    for tid, hands_message in enumerate(tracked_hands):
                        # 删除超过40帧未出现的手
                        if hands_message["absent"] > 40 * HANDS_MIX:
                            tracked_hands.pop(tid)
                        # 连线并更新手部轨迹表
                        if (hands_message["update"] == False and math.dist(hands_message["Wrist_coordinates"],
                                                                           (int(hands_landmarks[0].x * frame.shape[1]), int(hands_landmarks[0].y * frame.shape[0]))) < 120):
                            # 连线
                            cv2.line(Drawing_board, (int(hands_landmarks[8].x * frame.shape[1]), int(hands_landmarks[8].y * frame.shape[0])),
                                     hands_message["Index_finger_coordinates"], RED_COLOR, 5)
                            # 更新
                            tracked_hands[tid] = {"Wrist_coordinates": (int(hands_landmarks[0].x * frame.shape[1]), int(hands_landmarks[0].y * frame.shape[0])),
                                                "Index_finger_coordinates": (int(hands_landmarks[8].x * frame.shape[1]), int(hands_landmarks[8].y * frame.shape[0])),
                                                "absent": 0,
                                                "update": True
                                                }
                            hands_message_flag = True
                            continue
                        hands_message["absent"] += 1
                    # 创建新手
                    if not hands_message_flag:
                        # cv2.circle(Drawing_board, (int(hands_landmarks[12].x * frame.shape[1]), int(hands_landmarks[12].y * frame.shape[0])), 2, YELLOW_COLOR, 2)
                        tracked_hands.append({"Wrist_coordinates": (int(hands_landmarks[0].x * frame.shape[1]), int(hands_landmarks[0].y * frame.shape[0])),
                                            "Index_finger_coordinates": (int(hands_landmarks[8].x * frame.shape[1]), int(hands_landmarks[8].y * frame.shape[0])),
                                            "absent": 0,
                                            "update": False
                                            })

    # cv2.imshow("Drawing board", Drawing_board)

    mask = cv2.cvtColor(Drawing_board, cv2.COLOR_BGR2GRAY)
    frame = cv2.copyTo(Drawing_board, mask, frame)

    # frame = cv2.copyTo(Drawing_board, Drawing_board, frame)

    cv2.imshow('frame', frame)
