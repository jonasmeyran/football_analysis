import sys
sys.path.append('../')

class PlayerBallAssigner():
    def __init__(self) -> None:
        self.max_player_ball_distance = 70

    def get_center_of_bbox(self, bbox):
        x1, y1, x2, y2 = bbox
        return int((x1+x2)/2), int((y1+y2)/2)
    
    def measure_distance(self, p1, p2):
        return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)**0.5
    
    def assign_ball_to_player(self, players, ball_bbox):
        ball_position = self.get_center_of_bbox(ball_bbox)

        minimum_distance = 9999
        assign_player = -1

        for player_id, player in players.items():
            player_bbox = player["bbox"]

            distance_left = self.measure_distance((player_bbox[0], player_bbox[-1]), ball_position)
            distance_right = self.measure_distance((player_bbox[2], player_bbox[-1]), ball_position)

            distance = min(distance_left, distance_right)

            if distance < min(minimum_distance, self.max_player_ball_distance):
                minimum_distance = distance
                assign_player = player_id
        
        return assign_player
            