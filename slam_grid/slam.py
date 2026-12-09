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


def accept(log_new, log_old):
    accept_prob = np.minimum(1, np.exp(log_new-log_old))
    if np.random.binomial(n=1, p= accept_prob) == 1:
        return True
    else:
        return False


class SLAM:
    def __init__(self, filename):
        self.num_particles = 1
        self.num_angles = 360
        self.probs = np.zeros([self.num_particles])
        data = np.load(filename)
        self.odom = data["odom"]
        print("S=", self.odom)
        for b in range(len(self.odom)):
            self.odom[b][2] += .01
        self.scans = data["scans"]

        self.num_timesteps = len(self.scans)
        self.resolution = .05
        self.max_radius = 50
        self.origin = [-3.640, -1.2, -1.4]
        self.origin = [-13.640, -3.959, 0.0]
        self.origin = [-2.0, -2.0, 0.0]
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
        self.map_image = np.random.randint(0, 2, size=[60, 80]).astype(np.float32)*0.9+.01
        self.map_image = np.random.randint(0, 2, size=[60, 80]).astype(np.float32)*0.0+.01
        self.map_image = np.random.randint(0, 2, size=[120, 160]).astype(np.float32)*0.0+.01
        self.occ_image = np.random.randint(0, 2, size=[120, 160]).astype(np.float32)*0.0 + 0.5
#        self.map_image = self.map_image * 0.0 + .01
#        self.map_image = np.random.randint(0, 2, size=[118, 317]).astype(np.float32)
#        self.map_image[55:65, 150:170] = 0
#        self.map_image[55:65, 195:205] = 0
        self.map_image_height = self.map_image.shape[0]
        self.particles = np.array([[0,0,0]])
        self.num_particles = 1
#        self.particles = np.tile(
#            np.array([-3.640, -1.2, -1.57]), reps=(self.num_particles, 1))
        self.noise = np.random.normal(size=[self.num_timesteps, 3, self.num_particles])
        self.noise[0] = np.array([[0.0], [0.0], [0.0]])
        self.pos = []

    def logprob_range_predictions(self, raw_scan, particles):
#        print("SELF=", self.particles.shape)
        scan = skimage.transform.resize(raw_scan.astype(np.float32), (self.num_angles
,))
        image_coord = np.zeros_like(particles)
        image_coord[:, 0] = self.map_image_height - (particles[:, 1] - self.origin[1])/self.resolution
        image_coord[:, 1] = (particles[:, 0] - self.origin[0]) / self.resolution
#        image_coord[:, 1] = (self.particles[:, 0] - self.origin[0])/self.resolution
        map_coords = np.transpose(self.polar_map + image_coord[:, :2], axes=(3,2,0,1))
#        print("MAPCOoridaten=", image_coord)
        polar_coord_predictions = ndi.map_coordinates(self.map_image, map_coords, prefilter=False, order=0, cval=0.0)
#        print("LAS=", polar_coord_predictions[0][0][:20])
#        print("MAPCO=", map_coords[0,0,:10,:10])
        skimage.transform._warps._clip_warp_output(self.map_image, polar_coord_predictions, 'constant', 0.0, True)
        angles = (360 * particles[:, 2] / (2 * np.pi)).astype(np.int32)
        laser_frame_polar_predictions = np.array(
            [np.flip(np.roll(polar_map, angle, axis=0), axis=0) for (polar_map, angle
) in zip(polar_coord_predictions, angles)])
        clear = np.roll(np.cumsum(np.log(1-laser_frame_polar_predictions), axis=2), shift=1, axis=2)
        clear[:,:,0] = 0
        hit = np.log(laser_frame_polar_predictions)
        logprob = hit + clear
        locs = polar_coord_predictions*0.0
        locs[:,:] = np.array(range(self.max_radius))*self.resolution
        locs = np.transpose(locs, [0, 2, 1])
        pcomponent_logdensity = uniform.logpdf(scan[np.newaxis, :], loc=locs, scale=self.resolution)
        component_logdensity = np.transpose(pcomponent_logdensity, [0, 2, 1])
        log_prediction_density = scipy.special.logsumexp(component_logdensity+logprob , 2)-np.log(100)
#        print("LOG=", log_prediction_density)
        z_hit, z_rand, z_nan = .97, .01, .02
        log_z_hit, log_z_rand, log_z_nan = np.log(z_hit), np.log(z_rand), np.log(z_nan)
        log_out_of_range_prob = np.log(1-np.exp(clear[:,:, self.max_radius-1]))
        log_out_of_range_density = uniform.logpdf(scan, loc=np.zeros([self.num_particles, 360]) + 5.0, scale=20.0)
#ices]
#of_range_indices]
        log_rand_density = uniform.logpdf(scan, loc=log_prediction_density*0.0, scale
=25.0)
        log_density = scipy.special.logsumexp(np.stack([log_prediction_density + log_z_hit, log_out_of_range_prob + log_out_of_range_density, log_rand_density + log_z_rand]), axis=0)
        sensor_prob = np.nan_to_num(log_density-np.log(1-z_nan), nan=0.0) + np.isnan(
log_density)*log_z_nan
        return sensor_prob

    def sample_motion(self):
        particles = np.tile(
            np.array([0, 0, -1.57]), reps=(self.num_particles, 1))
        self.pos = []
        self.pos.append(particles)
        for t in range(len(self.scans)):
            if t < len(self.odom):
                particles = sample_motion_model_odometry(particles, self.odom[t], self.noise[t,0], self.noise[t,1], self.noise[t,2])
                self.pos.append(particles)
        #print("LEN=", len(self.pos), len(self.scans), self.scans.shape)


def sample_motion_model_odometry(last_particles, robot_frame_odom, sp1, sp2, sp3):
    # Loosely based on p136 of Probabilistic Robotics
    num_particles = last_particles.shape[0]
    particles = np.zeros([num_particles, 3])
#    sp1 = np.random.normal(size=num_particles)*0.0
#    sp2 = np.random.normal(size=num_particles)*0.0
#    sp3 = np.random.normal(size=num_particles)*0.0
    forward = robot_frame_odom[0]
    sample_forward = forward + .1*sp1*forward
    slide = robot_frame_odom[1]
    sample_slide = slide + .1*sp2*slide
    spin = robot_frame_odom[2]
    sample_spin = spin + .1*sp3*spin
    particles[:, 0] = last_particles[:, 0] + sample_forward * np.cos(last_particles[:, 2]) + sample_slide * np.cos(last_particles[:, 2] + np.pi/2)
    particles[:, 1] = last_particles[:, 1] + sample_forward * np.sin(last_particles[:, 2]) + sample_slide * np.sin(last_particles[:, 2] + np.pi/2)
    particles[:, 2] = last_particles[:, 2] + sample_spin
#        particles[:, 0] = last_particles[:, 0] + sp1*.1
#        particles[:, 1] = last_particles[:, 1] + sp2*.1
#        particles[:, 2] = last_particles[:, 2] + sp3*.2
    return particles

    
class SLAMNode(Node):
    def __init__(self):
        super().__init__("slam_node")
        self.declare_parameter('filename', 'odom.npz')
        filename = self.get_parameter('filename').get_parameter_value().string_value 
        self.slam = SLAM(filename)
        self.map_publisher = \
            self.create_publisher(OccupancyGrid, "my_map", 1)
        self.map_publisher1 = \
            self.create_publisher(OccupancyGrid, "my_map1", 1)
        self.prior_occupancy_prob = 0.2
        lidar_msg = LaserScan()
        lidar_msg.angle_min = 0.0
        lidar_msg.angle_max = 2 * np.pi
        lidar_msg.angle_increment = 2 * np.pi / 360
        lidar_msg.time_increment = 0.00019850002718158066
        lidar_msg.scan_time = 0.10004401206970215
        lidar_msg.range_min = 0.019999999552965164
        lidar_msg.range_max = 25.0
        lidar_msg.header.frame_id = "map"
        self.template_lidar_msg = lidar_msg
        self.laser_publisher = \
            self.create_publisher(LaserScan, "/laser_pt", 1)
        self.view_publisher = self.create_publisher(Marker, '/view_marker', 1)
        self.odom_publisher = self.create_publisher(Marker, '/odom_marker', 1)


    def create_view(self, pose, scan):
        # from a scan associated with a pose, produce associated points in ROS2 coords.
        mylist = []
        for b in range(360):
            x = np.cos(b*2*np.pi/360 + pose[2])*scan[b] + pose[0]
            y = np.sin(b*2*np.pi/360 + pose[2])*scan[b] + pose[1]
            if np.isnan(scan[b]):
                pass
            else:
                mylist.append([x,y])
        return mylist

    def publish_points(self, flat_points, flat_colors):
        # List of all points and colors describing an effective map
        marker = Marker()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = "map"
        marker.ns = "0"
        marker.id = 0
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = 0.0, 0.0, 0.0
        marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z = 0.0, 0.0, 0.0
        marker.pose.orientation.w = 1.0
        marker.scale.x, marker.scale.y, marker.scale.z = 0.03, 0.03, 0.05
        marker.points = [Point(x=x,y=y) for (x,y) in flat_points]
        marker.colors = [ColorRGBA(r=r, g=g, b=b, a=a) for (r,g,b,a) in flat_colors]
        marker.frame_locked = True
        self.view_publisher.publish(marker)


    def publish(self):
        flat_points = []
        flat_colors = []
#        print("SLAM=", self.slam.pos[200][0])
        for t in range(len(self.slam.scans)):
            points = self.create_view(self.slam.pos[t][0], self.slam.scans[t])
            for point in points:
                flat_points.append(point)
                flat_colors.append([1.0,.0,.0,.5])
        particles = np.tile(
            np.array([0, 0, -1.57]), reps=(self.slam.num_particles, 1))
        pos = []
        pos.append(particles)
        for t in range(len(self.slam.scans)):
            if t < len(self.slam.odom):
                particles = sample_motion_model_odometry(particles, self.slam.odom[t], 0.0,0.0, 0.0)
                pos.append(particles)
        for t in range(len(self.slam.scans)):
            points = self.create_view(pos[t][0], self.slam.scans[t])
            for point in points:
                flat_points.append(point)
                flat_colors.append([0.0,0.0,1.0,.5])
        self.publish_points(flat_points, flat_colors)


    def publish_lidar(self):
        lidar_msg = copy.deepcopy(self.template_lidar_msg)
        lidar_msg.ranges = self.slam.scans[0] 
#        print("PB", lidar_msg.ranges)
        lidar_msg.header.stamp = self.get_clock().now().to_msg()
        self.laser_publisher.publish(lidar_msg)



    def log_preds(self):
        particles = np.tile(
            np.array([-3.640, -1.2, -1.57]), reps=(self.slam.num_particles, 1))
        logs = self.slam.logprob_range_predictions(self.slam.scans[0], particles).sum()
        new_particles = sample_motion_model_odometry(particles, self.slam.odom[0])
        logs1 = self.slam.logprob_range_predictions(self.slam.scans[1], new_particles).sum()
        return logs + logs1

    def log_preds(self):
        logs = []
        for t in range(len(self.slam.scans)):
#        for t in range(2):
            logs.append(
                self.slam.logprob_range_predictions(self.slam.scans[t], self.slam.pos[t]).sum())
            if t < self.slam.num_timesteps:
                particles = self.slam.pos[t]
        return sum(logs)

    def resample_motion(self):
        t = np.random.randint(1,self.slam.num_timesteps)
        l = np.random.randint(3)
        x = self.slam.noise[t, l, 0]
        before = self.log_preds() + norm.pdf(x, loc=0, scale=1)
        self.slam.noise[t, 2, 0] = np.random.normal()
        self.slam.sample_motion()
        after = self.log_preds() + norm.pdf(self.slam.noise[t, l, 0], loc=0, scale=1)
#        if after < before:
        if accept(after, before):
            print("CHANGE POS")
        else:
            self.slam.noise[t, 2, 0] = x
            self.slam.sample_motion()

    def plot_odom(self):
        # List of all points and colors describing an effective map
        marker = Marker()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = "map"
        marker.ns = "0"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = 0.0, 0.0, 0.0
        marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z = 0.0, 0.0, 0.0
        marker.pose.orientation.w = 1.0
        marker.scale.x, marker.scale.y, marker.scale.z = 1.03, 0.03, 0.05
        marker.points = [Point(x=0.0,y=0.0), Point(x=1.0,y=2.0)]
        marker.colors = [ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0), ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0)]
        marker.color = ColorRGBA(r=1.0, g=1.0, b=0.0, a=1.0)
        marker.color.r = .7
        marker.color.a = 1.0
        marker.frame_locked = True
        self.view_publisher.publish(marker)

    def single(self):
            before = self.log_preds()
            picky = np.random.randint(self.slam.map_image.shape[0])
            pickx = np.random.randint(self.slam.map_image.shape[1])
            p1 = np.random.randint(2)*0.9 + .01
            old = self.slam.map_image[picky, pickx]
            self.slam.map_image[picky, pickx] = p1
            after = self.log_preds()
            if accept(after, before):
                print("CHANGE")
            else:
                self.slam.map_image[picky, pickx] = old
#            self.slam.occ_image[picky, pickx] = np.clip(np.exp(after-before),0,1)

    def double(self):
            before = self.log_preds()
            picky = np.random.randint(self.slam.map_image.shape[0])
            pickx = np.random.randint(self.slam.map_image.shape[1])
            p1 = np.random.randint(2)*0.9 + .01
            old = self.slam.map_image[picky:picky+2, pickx:pickx+2].copy()
            self.slam.map_image[picky:picky+2, pickx:pickx+2] = p1
            after = self.log_preds()
            if accept(after, before):
                print("CHANGE")
            else:
                self.slam.map_image[picky:picky+2, pickx:pickx+2] = old
#            self.slam.occ_image[picky, pickx] = np.clip(np.exp(after-before),0,1)

    def triple(self):
            before = self.log_preds()
            picky = np.random.randint(self.slam.map_image.shape[0])
            pickx = np.random.randint(self.slam.map_image.shape[1])
            p1 = np.random.randint(2)*0.9 + .01
            old = self.slam.map_image[picky:picky+4, pickx:pickx+4].copy()
            self.slam.map_image[picky:picky+4, pickx:pickx+4] = p1
            after = self.log_preds()
            if accept(after, before):
                print("CHANGE")
            else:
                self.slam.map_image[picky:picky+4, pickx:pickx+4] = old

    def run(self):
        print("RUN")
        self.plot_odom()
        self.slam.sample_motion()
        iter = 0
        while True:
            self.publish()
            if np.random.random() > 0.5:
#                if np.random.random() > .5:
#                    self.double()
#                else:
                self.triple()
            else:
                self.single()
#            self.slam.occ_image[picky, pickx] = np.clip(np.exp(after-before),0,1)
            if iter % 10 == 0:
                self.resample_motion()
                print("RES")
            self.resample_motion()
            my_map_msg = OccupancyGrid()
            my_map_msg.header.frame_id = "map"
            my_map_msg.info.resolution = self.slam.resolution
            my_map_msg.info.width = self.slam.map_image.shape[1]
            my_map_msg.info.height = self.slam.map_image.shape[0]
            my_map_msg.info.origin.position.x = self.slam.origin[0]
            my_map_msg.info.origin.position.y = self.slam.origin[1]

            my_map_msg.data = (np.flip(self.slam.map_image, axis=0)*100.0).reshape(-1).astype(np.int32).tolist()
            self.map_publisher.publish(my_map_msg)

            my_map_msg = OccupancyGrid()
            my_map_msg.header.frame_id = "map"
            my_map_msg.info.resolution = self.slam.resolution
            my_map_msg.info.width = self.slam.map_image.shape[1]
            my_map_msg.info.height = self.slam.map_image.shape[0]
            my_map_msg.info.origin.position.x = self.slam.origin[0]
            my_map_msg.info.origin.position.y = self.slam.origin[1]

            my_map_msg.data = (np.flip(self.slam.occ_image, axis=0)*100.0).reshape(-1).astype(np.int32).tolist()
            self.map_publisher1.publish(my_map_msg)



            iter += 1

    def exit(self):
        print("Exiting")
        self.destroy_node()



rclpy.init()
slam_node = SLAMNode()
atexit.register(slam_node.exit)
slam_node.run()

