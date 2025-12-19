import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import sys
import os

# Add root to path
sys.path.append(os.getcwd())

from core.analyzer import PoultryAnalyzer

class TestPoultryAnalyzer(unittest.TestCase):
    @patch('core.analyzer.YOLO')
    @patch('cv2.VideoCapture')
    @patch('cv2.VideoWriter')
    def test_analyze_video_logic(self, mock_writer, mock_capture, mock_yolo):
        # Setup Mock YOLO
        mock_model = MagicMock()
        mock_yolo.return_value = mock_model
        
        # Setup Mock Video Capture
        mock_cap_instance = MagicMock()
        mock_capture.return_value = mock_cap_instance
        mock_cap_instance.isOpened.side_effect = [True, True, True, False] # Open, 2 frames, then stop
        mock_cap_instance.read.side_effect = [
            (True, np.zeros((480, 640, 3), dtype=np.uint8)), # Frame 1
            (True, np.zeros((480, 640, 3), dtype=np.uint8)), # Frame 2
            (False, None)
        ]
        mock_cap_instance.get.side_effect = lambda prop: 30.0 if prop == 5 else 640 # FPS or Width
        
        # Setup Mock YOLO Results
        # Frame 1: 1 bird, ID 1
        mock_result1 = MagicMock()
        mock_result1.boxes.id =  MagicMock() # torch tensor
        mock_result1.boxes.id.int.return_value.cpu.return_value.tolist.return_value = [1]
        mock_result1.boxes.xywh.cpu.return_value.tolist.return_value = [[100, 100, 50, 60]] # Area = 3000
        mock_result1.boxes.xyxy.cpu.return_value.tolist.return_value = [[75, 70, 125, 130]]
        
        # Frame 2: 1 bird, ID 1 (moved slightly)
        mock_result2 = MagicMock()
        mock_result2.boxes.id = MagicMock()
        mock_result2.boxes.id.int.return_value.cpu.return_value.tolist.return_value = [1]
        mock_result2.boxes.xywh.cpu.return_value.tolist.return_value = [[105, 105, 50, 60]] # Area = 3000
        mock_result2.boxes.xyxy.cpu.return_value.tolist.return_value = [[80, 75, 130, 135]]
        
        mock_model.track.side_effect = [[mock_result1], [mock_result2]]

        # Run Analyzer
        analyzer = PoultryAnalyzer("dummy.pt")
        results = analyzer.analyze_video("dummy.mp4", "out.mp4")
        
        # Assertions
        self.assertEqual(len(results['counts']), 2)
        self.assertEqual(results['counts'][0]['count'], 1)
        self.assertEqual(len(results['weight_estimates']), 1)
        self.assertEqual(results['weight_estimates'][0]['track_id'], 1)
        self.assertEqual(results['weight_estimates'][0]['weight_index'], 3000.0) # 50 * 60
        
        print("Test passed: Logic verified with mocks.")

if __name__ == '__main__':
    unittest.main()
