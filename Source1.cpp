#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <vector>
#include <deque>
#include <unordered_map>

using namespace cv;
using namespace cv::dnn;
using namespace std;

vector<string> emotionLabels = { "Angry", "Disgust", "Fear", "Happy", "Sad", "Surprised", "Neutral" };
const int smoothFrame = 5;
const float IOU_THRESH = 0.3f;
const int LOST_FRAME_MAX = 10;

struct TrackFace {
    Rect box;
    int id;
    int lostCnt;
    deque<string> emoHist;
};

// 計算IOU重疊率
float calcIOU(Rect a, Rect b) {
    Rect inter = a & b;
    float interArea = inter.area();
    float unionArea = a.area() + b.area() - interArea;
    if (unionArea < 1e-6) return 0;
    return interArea / unionArea;
}

int main() {
    string modelPath = R"(E:\26-27\vs2026\hw\emotion\Project1\x64\Release\onnx_model.onnx)";
    string faceXml = R"(E:\26-27\vs2026\hw\emotion\Project1\x64\Release\haarcascade_frontalface_default.xml)";

    Net net = readNet(modelPath);
    if (net.empty())
    {
        cout << "ONNX模型載入失敗！記得解除檔案封鎖" << endl;
        system("pause");
        return -1;
    }

    CascadeClassifier faceCascade;
    faceCascade.load(faceXml);
    if (faceCascade.empty())
    {
        cout << "人臉XML載入失敗" << endl;
        system("pause");
        return -1;
    }

    VideoCapture cap(0);
    if (!cap.isOpened())
    {
        cout << "無法開啟攝像頭" << endl;
        system("pause");
        return -1;
    }

    Mat frame;
    vector<TrackFace> trackList;
    int nextId = 1;

    while (cap.read(frame))
    {
        vector<Rect> detectFaces;
        Mat gray;
        cvtColor(frame, gray, COLOR_BGR2GRAY);
        faceCascade.detectMultiScale(gray, detectFaces, 1.1, 3, 0, Size(30, 30));

        // 過濾細小假人臉，消除背景誤檢
        vector<Rect> realFaces;
        for (auto& r : detectFaces) {
            if (r.width > 60 && r.height > 60) {
                realFaces.push_back(r);
            }
        }
        detectFaces.swap(realFaces);

        // 重置所有追蹤對象lost計數
        for (auto& t : trackList) t.lostCnt++;
        vector<bool> matchedDetect(detectFaces.size(), false);

        // 匹配舊追蹤框同新檢測框
        for (auto& track : trackList)
        {
            float bestIOU = 0;
            int bestIdx = -1;
            for (int d = 0; d < detectFaces.size(); d++)
            {
                if (matchedDetect[d]) continue;
                float iou = calcIOU(track.box, detectFaces[d]);
                if (iou > bestIOU)
                {
                    bestIOU = iou;
                    bestIdx = d;
                }
            }
            if (bestIdx >= 0 && bestIOU > IOU_THRESH)
            {
                track.box = detectFaces[bestIdx];
                track.lostCnt = 0;
                matchedDetect[bestIdx] = true;
            }
        }

        // 新檢測到、未匹配嘅人臉，新增追蹤項目
        for (int d = 0; d < detectFaces.size(); d++)
        {
            if (!matchedDetect[d])
            {
                TrackFace newTrack;
                newTrack.box = detectFaces[d];
                newTrack.id = nextId++;
                newTrack.lostCnt = 0;
                trackList.push_back(newTrack);
            }
        }

        // 移除太久損失追蹤嘅人臉
        vector<TrackFace> newTrackList;
        for (auto& t : trackList)
        {
            if (t.lostCnt <= LOST_FRAME_MAX)
                newTrackList.push_back(t);
        }
        trackList.swap(newTrackList);

        putText(frame, "Face count: " + to_string(trackList.size()), Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(0, 255, 0), 2);

        // 逐個處理每個追蹤中人臉
        for (auto& track : trackList)
        {
            Rect faceBox = track.box;
            rectangle(frame, faceBox, Scalar(0, 255, 0), 2);

            Mat faceAI = gray(faceBox);
            resize(faceAI, faceAI, Size(48, 48));
            faceAI.convertTo(faceAI, CV_32F);
            faceAI = faceAI / 255.0f;
            Mat blob = blobFromImage(faceAI, 1, Size(48, 48), Scalar(), false);
            net.setInput(blob);
            Mat pred = net.forward();
            Point maxLoc;
            minMaxLoc(pred, NULL, NULL, NULL, &maxLoc);
            string rawEmo = emotionLabels[maxLoc.x];

            track.emoHist.push_back(rawEmo);
            if (track.emoHist.size() > smoothFrame)
                track.emoHist.pop_front();
            unordered_map<string, int> cnt;
            for (auto& s : track.emoHist) cnt[s]++;
            string bestEmo = track.emoHist[0];
            int maxC = 0;
            for (auto& p : cnt)
            {
                if (p.second > maxC)
                {
                    maxC = p.second;
                    bestEmo = p.first;
                }
            }
            String info = "Face" + to_string(track.id) + ":" + bestEmo;
            putText(frame, info, Point(faceBox.x, faceBox.y - 10), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255, 0, 0), 2);
        }

        imshow("AI Emotion Detect", frame);
        if (waitKey(1) == 27) break;
    }
    cap.release();
    destroyAllWindows();
    return 0;
}
