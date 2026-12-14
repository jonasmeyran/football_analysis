from utils import read_video, save_video
from trackers import Tracker, Corrected_tracker
from team_assigner import TeamAssigner
import time
import numpy as np
from player_ball_assigner import PlayerBallAssigner
from pathlib import Path

def main():
    Path("stubs").mkdir(parents=True, exist_ok=True)
    Path("output_videos").mkdir(parents=True, exist_ok=True)
    video_frames = read_video('input_videos/08fd33_4.mp4')

    # Initialize tracker
    tracker = Tracker('models/best.pt')
    tracks = tracker.get_object_tracks(video_frames, read_from_stub=False, stub_path='stubs/track_stubs.pkl')

    # Interpolation Ball Positions
    start = time.time()
    tracks["ball"] = tracker.interpolate_ball_position(tracks["ball"])
    print("Execution time correction ball position:", time.time() - start)

    # Assign Player team
    start = time.time()
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0],
                                    tracks['players'][0])

    for frame_number, player_track in enumerate(tracks['players']):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_number],
                                                 track["bbox"],
                                                 player_id)
            tracks["players"][frame_number][player_id]['team'] = team
    print("Execution time team assignment:", time.time() - start)

    # Correction player tracks
    start = time.time()
    tracker.reformat_tracks_for_correction(tracks)
    corrected_tracker = Corrected_tracker()
    corrected_tracker.delete_empty_tracks()
    corrected_tracker.correct_team_assignment()
    corrected_tracker.correct_tracking_id()
    tracks["players"] = corrected_tracker.reformat()
    print("Execution time correction tracker:", time.time() - start)

    # Color assignment
    start = time.time()
    for frame_number, player_track in enumerate(tracks['players']):
        for player_id, track in player_track.items():
            team = tracks["players"][frame_number][player_id]['team']
            tracks["players"][frame_number][player_id]['team_color'] = team_assigner.team_colors[team]
    print("Execution time color assignment:", time.time() - start)

    # Assign Ball Aquisition
    start = time.time()
    player_assigner = PlayerBallAssigner()
    team_ball_control = []
    for frame_num, player_track in enumerate(tracks['players']):
        ball_bbox = tracks['ball'][frame_num][1]['bbox']
        assign_player = player_assigner.assign_ball_to_player(player_track, ball_bbox)
        
        if assign_player != -1:
            tracks['players'][frame_num][assign_player]['has_ball'] = True
            team_ball_control.append(tracks['players'][frame_num][assign_player]['team'])
        else:
            team_ball_control.append(team_ball_control[-1])
    
    team_ball_control = np.array(team_ball_control)

    print("Execution time ball aquisition:", time.time() - start)

    # Draw outputs
    ## Draw object tracks

    start = time.time()
    output_video_frames = tracker.draw_anotations(video_frames=video_frames, tracks=tracks, team_ball_control=team_ball_control)
    save_video(output_video_frames, 'output_videos/output_video.avi')
    print("Execution time draw object tracks:", time.time() - start)

if __name__ == '__main__':
    main()