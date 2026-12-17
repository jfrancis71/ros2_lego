import atexit
import copy
import numpy as np
import skimage
import scipy
from scipy import ndimage as ndi
from scipy.stats import uniform, norm, vonmises
from rclpy.node import Node
import rclpy
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
import scipy.stats as stats


def accept(log_new, log_old):
    accept_prob = np.minimum(1, np.exp(log_new-log_old))
    if np.random.binomial(n=1, p= accept_prob) == 1:
        return True
    else:
        return False


def replay_motion_model_odometry(last_particles, robot_frame_odom, sp1, sp2, sp3):
    # Loosely based on p136 of Probabilistic Robotics
    num_particles = last_particles.shape[0]
    particles = np.zeros([num_particles, 3])
    forward = robot_frame_odom[0]
    sample_forward = forward + .1*sp1*forward
    slide = robot_frame_odom[1]
    sample_slide = slide + .1*sp2*slide
    spin = robot_frame_odom[2]
    sample_spin = spin + .1*sp3*spin
    particles[:, 0] = last_particles[:, 0] + sample_forward * np.cos(last_particles[:
, 2]) + sample_slide * np.cos(last_particles[:, 2] + np.pi/2)
    particles[:, 1] = last_particles[:, 1] + sample_forward * np.sin(last_particles[:
, 2]) + sample_slide * np.sin(last_particles[:, 2] + np.pi/2)
    particles[:, 2] = last_particles[:, 2] + sample_spin
#        particles[:, 0] = last_particles[:, 0] + sp1*.1
#        particles[:, 1] = last_particles[:, 1] + sp2*.1
#        particles[:, 2] = last_particles[:, 2] + sp3*.2
    return particles


class SLAM:
    def __init__(self, filename):
        data = np.load(filename)
        self.odom = data["odom"]
        for b in range(len(self.odom)):
#            self.odom[b][2] += .25
            self.odom[b][2] += .0
        self.scans = data["scans"]
        self.num_particles = 1
        self.num_timesteps = len(self.scans)
        self.origin = [-13.64, -3.959]
#        self.origin = [0.0, 0.0]
        self.cells_height = 150
        self.cells_width = 417

        self.num_angles = 360
        self.resolution = .05
        self.max_radius = 100
        k_radius = 100 / 100
        k_angle = self.num_angles / (2 * np.pi)
        def polar_map_fn(output_coords):
            angle = output_coords[:, 1] / k_angle
            rr = ((output_coords[:, 0] / k_radius) * np.sin(angle))
            cc = ((output_coords[:, 0] / k_radius) * np.cos(angle))
            coords = np.column_stack((cc, rr))
            return coords
        polar_map = skimage.transform.warp_coords(polar_map_fn, (self.num_angles, self.max_radius))
        # The last column gives (x,y) coordinates in our image grid of point
        # using polar coordinates from the first two indices.
        # polar_map has shape [self.num_angles, self.num_radius, 1, 2]
        # The dim 1 in 2nd from last above is for fast broadcast with particles
        self.polar_map = np.transpose(polar_map, axes=(1, 2, 0))[:, :, np.newaxis, :]

        self.noise = np.random.normal(size=[self.num_timesteps, 3, self.num_particles])
        self.noise[0] = np.array([[0.0], [0.0], [0.0]])
        self.neg= np.zeros([self.cells_height, self.cells_width]) + 2
        self.pos= np.zeros([self.cells_height, self.cells_width]) + 0.5
        self.particles = np.tile(
            np.array([0.0, 0.0, 0.0]), reps=(self.num_particles, 1))
        x = np.random.uniform(0, self.cells_width, size=self.num_particles)
        y = np.random.uniform(0, self.cells_height, size=self.num_particles)
#        self.particles[:,0] = x*self.resolution - self.origin[0]
#        self.particles[:,1] = y*self.resolution - self.origin[1]
#        self.particles[:,2] = np.random.uniform(0, 360, size=self.num_particles)/360
        self.particles[:,0] = x*self.resolution
        self.particles[:,1] = y*self.resolution
        self.particles[:,2] = 2*np.pi*np.random.uniform(0, 360, size=self.num_particles)/360
#        self.particles[0] = np.array([0.3, 0.5, -1.57])


    def replay_sample_motion(self):
        particles = np.tile(
            np.array([0, 0, -1.57]), reps=(self.num_particles, 1))
        self.pose = []
        self.pose.append(particles)
        for t in range(len(self.scans)):
            if t < len(self.odom):
                particles = replay_motion_model_odometry(particles, self.odom[t], self.noise[t,0], self.noise[t,1], self.noise[t,2])
                self.pose.append(particles)

    def update(self):
        self.replay_sample_motion()
        self.neg= np.zeros([self.cells_height, self.cells_width]) + 2
        self.pos= np.zeros([self.cells_height, self.cells_width]) + 0.5
#        for t in range(len(self.scans)):
        for t in range(15):
            print("T=", t)
            tx, ty, theta = self.pose[t][0]
            self.update_scan(tx, ty, theta, t)
        print("FINISHED")

    def update_scan(self, tx, ty, theta, scan_num):
        for x in range(self.cells_width):
            for y in range(self.cells_height):
                row = int((ty-self.origin[1])*(1/.05))
                col = int((tx-self.origin[0])*(1/.05))
                distance = np.sqrt( (row-y)**2 + (col-x)**2 )
                angle = np.arctan2(y-row, x-col)
                lidar_idx = int((angle-theta) * len(self.scans[scan_num]) / (2*np.pi))
                lidar_idx = min(lidar_idx, 359)
                myrange = self.scans[scan_num][lidar_idx]/.05
                if distance < myrange - 2:
                    self.neg[y, x] += 1.0
                elif distance < myrange + 2:
                    self.pos[y, x] += 1.0

    def logprob_range_predictions(self, scan):
        predictions = self.range_predictions(self.particles)
        logprobs_ranges = self.logprob_range_predictions1(predictions, scan)
        return logprobs_ranges

    def logprob_range_predictions1(self, predictions, raw_scan):
        scan = skimage.transform.resize(raw_scan.astype(np.float32), (self.num_angles,))
        z_hit, z_rand = .99, .01
        log_z_hit, log_z_rand = np.log(z_hit), np.log(z_rand)
        log_in_range_density = norm.logpdf(scan[np.newaxis, :], loc=predictions, scale=.1)
        log_out_of_range_density = uniform.logpdf(scan, loc=np.zeros_like(predictions) + 5.0, scale=20.0)
        in_range_indices = np.where(predictions>=-.5)
        out_of_range_indices = np.where(predictions<-.5)
        log_prediction_density = np.zeros_like(predictions)
        log_prediction_density[in_range_indices] = log_in_range_density[in_range_indices]
        log_prediction_density[out_of_range_indices] = log_out_of_range_density[out_of_range_indices]
        log_rand_density = uniform.logpdf(scan, loc=predictions*0.0, scale=25.0)
        log_density = np.nan_to_num(scipy.special.logsumexp(np.stack([log_prediction_density + log_z_hit, log_rand_density + log_z_rand]), axis=0))
        logpdf = np.nan_to_num(log_density)
        return log_density

    def range_predictions(self, particles):
        map_image = (stats.beta.mean(self.pos, self.neg) > .5)*1.0
#        print("MAP=", map_image[50])
#        print("RAW=", stats.beta.mean(self.neg, self.pos)[50])
        image_coord = np.zeros_like(particles)
        image_coord[:, 0] = self.cells_height - (particles[:, 1] - self.origin[1])/self.resolution
        image_coord[:, 1] = (particles[:, 0] - self.origin[0])/self.resolution
        map_coords = np.transpose(self.polar_map + image_coord[:, :2], axes=(3,2,0,1))
        polar_coord_predictions = ndi.map_coordinates(map_image, map_coords, prefilter=False, order=0, cval=0.0)
        skimage.transform._warps._clip_warp_output(map_image, polar_coord_predictions, 'constant', 0.0, True)
        # where argmax has several equal maxima, it returns the first.
        # hence returns closest point
        ranges = np.argmax(polar_coord_predictions, axis=2)*self.resolution
        out_of_range_indices = np.where(np.max(polar_coord_predictions, axis=2)==0)
        ranges[out_of_range_indices] = -1
        angles = (360 * particles[:, 2] / (2*np.pi)).astype(np.int32)
        laser_frame_range_predictions = np.array([np.flip(np.roll(range, angle)) for (range,angle) in zip(ranges, angles)])
        return laser_frame_range_predictions


class SLAMNode(Node):
    def __init__(self):
        super().__init__("slam_node")
        self.declare_parameter('filename', 'odom.npz')
        filename = self.get_parameter('filename').get_parameter_value().string_value
        self.slam = SLAM(filename)
        self.map_publisher = \
            self.create_publisher(OccupancyGrid, "my_map", 1)
        self.lidar_subscription = self.create_subscription(
            LaserScan,
            "/scan",
            self.lidar_callback,
            1)
        self.marker_publisher = self.create_publisher(Marker, '/position_marker', 1)
        self.slam.update()
        self.publish()


    def publish_pos(self, pose):
        marker = Marker()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = "map"
        marker.ns = "basic_shapes"
        marker.id = 0
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = 0.0, 0.0, 0.0
        marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z = 0.0, 0.0, 0.0
        marker.pose.orientation.w = 1.0
        marker.scale.x, marker.scale.y, marker.scale.z = 0.3, 0.3, 0.5
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.3, 1.0, 1.0, 1.0
        marker.points = [Point(x=pose[0],y=pose[1])]
        marker.frame_locked = True
        self.marker_publisher.publish(marker)



    def lidar_callback(self, lidar_msg):
        print("LIDAR MSG RECEIVED")
        scan = np.array(lidar_msg.ranges)
        l = self.slam.logprob_range_predictions(scan)
        print(l.shape)
#        print("S=", self.slam.particles)
        tot = l.sum(axis=1)
        print("TOT=", tot)
        c = np.argmax(tot)
        position = self.slam.particles[c]
        print("C=", c, tot[c], self.slam.particles[c])
        self.publish_pos(position)

    def publish(self):
        my_map_msg = OccupancyGrid()
        my_map_msg.header.stamp = self.get_clock().now().to_msg()
        my_map_msg.header.frame_id = "map"
        my_map_msg.info.resolution = .05
        my_map_msg.info.width = self.slam.cells_width
        my_map_msg.info.height = self.slam.cells_height
        my_map_msg.info.origin.position.x = self.slam.origin[0]
        my_map_msg.info.origin.position.y = self.slam.origin[1]
        mymap = stats.beta.mean(self.slam.neg, self.slam.pos)*100.0
        my_map_msg.data = mymap.reshape(-1).astype(np.int32).tolist()
        self.map_publisher.publish(my_map_msg)


    def run(self):
        print("RUN")
        iter = 0
        while True:
            self.slam.update()
            self.publish()
            iter += 1

    def exit(self):
        print("Exiting")
        self.destroy_node()
        rclpy.shutdown()


rclpy.init()
slam_node = SLAMNode()
atexit.register(slam_node.exit)
slam_node.run()
