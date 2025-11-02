import mujoco 
# from gym_robotics.utils import mujoco_utils

from gymnasium import spaces
# from gym_robotics import GoalEnv 

import numpy as np 
import os 
import time
from typing import Optional # Added for Optional type hint

# --- Modified RoboArmFetchPickPlaceEnv Class ---

class RoboArmFetchPickPlaceEnv(): 
    gripper_name = "gripper_prop_link"
    robot_base_id_id = 'base_link'
    left_finger = "left_finger_link"
    right_finger = "right_finger_link"
    main_object = "box"
    main_object_gripping_markers = ["marker_xpos", "marker_xneg"]
    
    # Corrected attribute:
    base_name = 'base_link' # Assuming 'robot_base_id_id' is the name, using 'base_link' for consistency

    def __init__(self, 
                 model_file_path, 
                 main_object_markers=None , 
                 joint_qpos_limitations=None , 
                 finger_bodies= None , 
                 main_object = 'box', 
                 n_substeps=20, 
                 n_actions=8, 
                 random_target_position_range = 0.1, 
                 render_mode: Optional[str] = None, 
                 has_object = False, 
                 
                 # rendering arguments
                 width = 712, 
                 height = 512, 
                 ): 
        
        if os.path.exists(model_file_path): 
            # Renaming for clarity and consistency with mujoco_utils usage
            help(mujoco.MjModel)
            self.model = mujoco.MjModel.from_xml_path(model_file_path)
            self.data = mujoco.MjData(self.model)
        else: 
            print(f"No found file named {model_file_path}")
            # Raising an error is generally better than returning None from __init__
            raise FileNotFoundError(f"MuJoCo model file not found at {model_file_path}") 

        self.mo_name = self.main_object if main_object is None else main_object
        self.mo_markers_name = self.main_object_gripping_markers if main_object_markers is None else main_object_markers
        self.finger_names = [self.right_finger, self.left_finger] if finger_bodies is None else finger_bodies

        # Assume joint_qpos_limitations is the number of joints to observe/control
        if joint_qpos_limitations is None:
             # Assuming control over the first 7 joints (e.g., arm joints) if not specified
             self.max_qpos = 7 
        else:
             self.max_qpos = joint_qpos_limitations

        self.n_substeps = n_substeps
        self.n_actions = n_actions 
        self.random_dist_ = random_target_position_range

        self.render_mode = render_mode
        self.has_object = has_object

        # Rendering setup
        self.width = width
        self.height = height
        self.viewer = None # Initialize viewer

        # Must be called after model/data initialization
        self.initialize_coordinates()
        
    def get_body_id(self, bodyname): 
         help(self.model.body(bodyname))

    def initialize_coordinates(self,): 
        
        self.gripper_id = self.get_body_id(self.gripper_name).pos
        print(self.gripper_id)
        # Using body_name2id for robot_base_id
        self.robot_base_id = self.get_body_id(self.base_name) 
        # Using body id to access xpos
        self.initial_base_pos = self.data.xpos[self.robot_base_id] 
        
        # NOTE: self.body_name2id is not defined, assuming it should be self.model.body_name2id
        self.fingers_ids = [self.get_body_id(finger_name) for finger_name in self.finger_names]

        self.object_markers_ids = [self.model.site_name2id(i) for i in self.mo_markers_name]
        self.object_id = self.get_body_id(self.mo_name)
        self.object_initial_pos = self.data.xpos[self.object_id]

        # TAKE THE FIRST GOAL HERE!!! 
        self.goal = self.sample_goal() 

    def sample_goal(self, ): 
        if self.has_object: 
            # random place to place 
            goal = self.initial_base_pos[:3] + np.random.uniform(
                -self.random_dist_, 
                self.random_dist_, size = 3)
            
        else: 
            goal = self.object_initial_pos[:3]

        return goal.copy() 
            
            

    def get_obs(self, 
                # Okat lets think little bit there
                # We will need the joints qpos and velocities
                joints_qpos:np.ndarray, 
                joints_qvels:np.ndarray, 
                # next, gripper xpos and velocity, not the joint,
                # just the like object that holds together fingers of a robot???
                gripper_xpos,
                gripper_rot,  
                gripper_vel, 
                # next, logically going to the the our main object, the object the 
                # robot is supposed to grab
                mo_xpos, 
                ): 
        
        if self.has_object: 
            # global + relative 
            achieved_goal = mo_xpos
        else: 
            achieved_goal = gripper_xpos

        other_obs = np.concatenate([
            # Slicing the input arrays based on the limit
            joints_qpos[:self.max_qpos].ravel(), 
            joints_qvels[:self.max_qpos].ravel(), 

            gripper_xpos.ravel(), # Added gripper_xpos to observations
            gripper_rot.ravel(), 
            gripper_vel.ravel(), 
            np.array([1 if self.has_object else 0]),  
        ])

        return {
            'observations': other_obs.copy(), 
            'achieved_goal': achieved_goal, 
            'desired_goal': self.goal
        }
    
    def generate_obs(self,): 
        # Corrected indexing to observe/control the first self.max_qpos joints
        joint_qpos = self.data.qpos[:self.max_qpos] 
        joint_qvels = self.data.qvel[:self.max_qpos]

        gripper_xpos = self.data.xpos[self.gripper_id]
        
        # Ensure model and data are passed for mujoco_utils
        gripper_rot = []
        gripper_vel = []
        mo_xpos = self.data.xpos[self.object_id]
        
        return self.get_obs(joint_qpos, 
                            joint_qvels, 
                            gripper_xpos, 
                            gripper_rot, 
                            gripper_vel, 
                            mo_xpos)

    # --- ADDED RENDER FUNCTION ---
    def render(self):
        """
        Renders the environment based on the configured render_mode.
        """
        if self.render_mode is None:
            return

        if self.render_mode == "human":
            if self.viewer is None:
                from mujoco import viewer as mjviewer # Using mujoco.viewer
                self.viewer = mjviewer.launch_passive(self.model, self.data)
            
            # Update the viewer
            self.viewer.sync()
            
            # Return the viewer's active status (e.g., if window is still open)
            return self.viewer.is_running()

        elif self.render_mode == "rgb_array":
            if self.viewer is None:
                # Use MjRenderContext for offscreen rendering
                self.viewer = mujoco.MjRenderContext(self.model, 0)
                self.viewer.set_resolution(self.width, self.height)

            # Render the scene
            self.viewer.update_scene(self.data)
            # Fetch the RGB image
            img = self.viewer.render(self.width, self.height)
            return img

        return None
    
    # Optional: cleanup the viewer
    def close(self):
        if self.viewer is not None:
            if hasattr(self.viewer, 'close'):
                self.viewer.close()
            self.viewer = None

# --- END OF CLASS ---

# --- Test Environment Setup and get_obs ---

def run_environment_and_test_obs(model_path):
    print("--- Testing RoboArmFetchPickPlaceEnv ---")
    try:
        # 1. Initialize the environment (using render_mode='rgb_array' for testing)
        env = RoboArmFetchPickPlaceEnv(
            model_file_path=model_path,
            joint_qpos_limitations=7, # Assuming the first 7 joints are the arm
            render_mode='rgb_array',
            has_object=True
        )
        print(f"Environment initialized with model: {model_path}")

        # 2. Check the initial observation
        initial_obs = env.generate_obs()
        print("\nInitial Observation Generated:")
        print(f"  Observations shape: {initial_obs['observations'].shape}")
        print(f"  Achieved Goal (mo_xpos): {initial_obs['achieved_goal']}")
        print(f"  Desired Goal: {initial_obs['desired_goal']}")
        
        # Expected observation size check (e.g., 7 qpos + 7 qvel + 3 gripper_xpos + 3 gripper_rot + 3 gripper_vel + 1 has_object = 24)
        expected_size = 7 + 7 + 3 + 3 + 3 + 1
        if initial_obs['observations'].shape[0] == expected_size:
             print(f"  ✅ Observation size is correct ({expected_size}).")
        else:
             print(f"  ❌ Observation size is incorrect. Expected {expected_size}, got {initial_obs['observations'].shape[0]}.")

        # 3. Test the render function (offscreen rendering)
        rgb_array = env.render()
        if rgb_array is not None:
            print(f"\nRender Test (rgb_array):")
            print(f"  Rendered image shape: {rgb_array.shape}")
            print(f"  ✅ Render function returned an image array.")
        else:
            print("\nRender Test (rgb_array): Render function returned None.")
            
        # 4. Optional: Close the environment/viewer
        env.close()
        print("\nEnvironment closed.")

    except FileNotFoundError as e:
        print(f"\n🚫 ERROR: Model file not found. Please provide a valid MuJoCo XML path. ({e})")
    except Exception as e:
        print(f"\n🚫 An unexpected error occurred during the test: {e}")

run_environment_and_test_obs("trossen_vx300s\scene.xml")