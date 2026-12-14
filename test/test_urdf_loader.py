#!/usr/bin/env python

import general_robotics_toolbox as rox
import numpy as np
import pytest
import os

# xacro = pytest.importorskip("xacro")
# rospkg = pytest.importorskip("rospkg")

from general_robotics_toolbox import urdf

## ROS package not available during CI
# def test_irb6640():   
#     # robot = urdf.robot_from_xacro_file("test/irb6640_180_255_nogeom.xacro", "rpi_general_robotics_toolbox_py")
#     # _assert_robot(robot)
#     robot2 = urdf.robot_from_xml_file("test/irb6640_180_255_nogeom.urdf", "rpi_general_robotics_toolbox_py")
#     _assert_robot(robot2)
#     robot3 = urdf.robot_from_xml_file("test/irb6640_180_255_nogeom_twist.urdf", "rpi_general_robotics_toolbox_py")        
#     _assert_robot(robot3)

def _get_absolute_path(fname):
    dirname = os.path.dirname(os.path.realpath(__file__))
    return dirname + "/" + fname

def test_irb6640():
    robot2 = urdf.robot_from_xml_file(_get_absolute_path("irb6640_180_255_nogeom.urdf"))
    _assert_robot(robot2)
    robot3 = urdf.robot_from_xml_file(_get_absolute_path("irb6640_180_255_nogeom_twist.urdf"))        
    _assert_robot(robot3)

def _assert_robot(robot):
    np.testing.assert_allclose(robot.H, np.array([[0.,0.,0.,1.,0.,1.],[0.,1.,1.,0.,1.,0.],[1.,0.,0.,0.,0.,0.]]), atol=1e-4)
    np.testing.assert_allclose(robot.P, np.array([[0.,0.32,0.,0.,1.142,0.2,0.],[0.,0.,0.,0.,0.,0.,0.],[0.78,0.,1.075,0.2,0.,0.,0.]]), atol=1e-4)
    np.testing.assert_allclose(robot.joint_type, np.array([0.,0.,0.,0.,0.,0.]), atol=1e-4)
    np.testing.assert_allclose(robot.joint_lower_limit, np.array([-2.967,-1.134,-3.142,-5.236,-2.094,-6.283]), atol=1e-4)
    np.testing.assert_allclose(robot.joint_upper_limit, np.array([2.967,1.4855,1.222,5.236,2.094,6.283]), atol=1e-4)
    np.testing.assert_allclose(robot.joint_vel_limit, np.array([1.7453,1.5707,1.5707,2.9671,2.4435,3.3161]), atol=1e-4)
    np.testing.assert_allclose(robot.R_tool, np.array([[0,0,1], [0,1,0], [-1,0,0]]), atol=1e-4)
    np.testing.assert_allclose(robot.p_tool, [0,0,0], atol=1e-4)

## ROS package not available during CI
# def test_sda10f():
#     with pytest.raises(AssertionError):
#         urdf.robot_from_xml_file("test/sda10f_nogeom.urdf", "rpi_general_robotics_toolbox_py")
    
#     left_robot = urdf.robot_from_xml_file("test/sda10f_nogeom.urdf", "rpi_general_robotics_toolbox_py", tip_link='arm_left_link_tool0')
#     _assert_left_robot(left_robot)
    
#     right_robot = urdf.robot_from_xml_file("test/sda10f_nogeom.urdf", "rpi_general_robotics_toolbox_py", root_link='torso_link_b1', tip_link='arm_right_link_tool0')
#     _assert_right_robot(right_robot)
    
def _assert_left_robot(robot):
    np.testing.assert_allclose(robot.H, np.array([[0.,0.,0.,0.,0.,0.,0.,0.],[0.,1.,0.,1.,0.,-1.,0.,1.],[1.,0,-1.,0.,1.,0.,1.,0.]]), atol=1e-4)
    np.testing.assert_allclose(robot.P, np.array([[0.0926,0.0999,0.,0.,0.,0.,0.,0.,0.],[0.,0.0275,0.2255,0.169,0.181,0.1936,0.155,0.168,0.],[0.8835,0.3221,0.0577,-0.0454,-0.0085,0.0155,0.008,-0.015,0.]]), atol=1e-4)
    np.testing.assert_allclose(robot.joint_type, np.array([0.,0.,0.,0.,0.,0.,0.,0.]), atol=1e-4)
    np.testing.assert_allclose(robot.joint_lower_limit, np.array([-2.957,-3.13,-1.9,-2.95,-2.36,-3.13,-1.9,-3.13]), atol=1e-4)
    np.testing.assert_allclose(robot.joint_upper_limit, np.array([2.957,3.13,1.9,2.95,2.36,3.13,1.9,3.13]), atol=1e-4)
    np.testing.assert_allclose(robot.joint_vel_limit, np.array([2.26,2.95,2.95,2.95,2.95,3.48,3.48,6.97]), atol=1e-4)
    np.testing.assert_allclose(robot.R_tool, np.array([[-1,0,0],[0,0,-1],[0,-1,0]]), atol=1e-4)
    np.testing.assert_allclose(robot.p_tool, np.zeros((3,)), atol=1e-4)

def _assert_right_robot(robot):
    np.testing.assert_allclose(robot.H, np.array([[0.,0.,0.,0.,0.,0.,0.],[1.,0.,1.,0.,-1.,0.,1.],[0.,1.,0.,-1.,0.,-1.,0.]]), atol=1e-4)
    np.testing.assert_allclose(robot.P, np.array([[0.1,0.,0.,0.,0.,0.,0.,0.],[-0.0275,-0.2255,-0.169,-0.181,-0.1936,-0.155,-0.168,0.],[0.3221,0.0577,-0.0454,-0.0085,0.0155,0.008,-0.015,0.]]), atol=1e-4)
    np.testing.assert_allclose(robot.joint_type, np.array([0.,0.,0.,0.,0.,0.,0.]), atol=1e-4)
    np.testing.assert_allclose(robot.joint_lower_limit, np.array([-3.13,-1.9,-2.95,-2.36,-3.13,-1.9,-3.13]), atol=1e-4)
    np.testing.assert_allclose(robot.joint_upper_limit, np.array([3.13,1.9,2.95,2.36,3.13,1.9,3.13]), atol=1e-4)
    np.testing.assert_allclose(robot.joint_vel_limit, np.array([2.95,2.95,2.95,2.95,3.48,3.48,6.97]), atol=1e-4)
    np.testing.assert_allclose(robot.R_tool, np.array([[1,0,0],[0,0,1],[0,-1,0]]), atol=1e-4)
    np.testing.assert_allclose(robot.p_tool, np.zeros((3,)), atol=1e-4)
    

_inertia_urdf = """<?xml version="1.0"?>
<robot name="inertia_test">
  <link name="base_link"/>
  <link name="link_1">
    <inertial>
      <origin xyz="0.1 0 0" rpy="0 0 0"/>
      <mass value="2.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.03"/>
    </inertial>
  </link>
  <link name="link_1a">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>
    </inertial>
  </link>
  <link name="link_2">
    <inertial>
      <origin xyz="0 0 0.2" rpy="0 0 0"/>
      <mass value="3.0"/>
      <inertia ixx="0.04" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.06"/>
    </inertial>
  </link>
  <joint name="joint_1" type="revolute">
    <parent link="base_link"/>
    <child link="link_1"/>
    <origin xyz="0 0 0.5" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" velocity="1" effort="1"/>
  </joint>
  <joint name="link_1a_joint" type="fixed">
    <parent link="link_1"/>
    <child link="link_1a"/>
    <origin xyz="0.3 0 0" rpy="0 0 0"/>
  </joint>
  <joint name="joint_2" type="revolute">
    <parent link="link_1a"/>
    <child link="link_2"/>
    <origin xyz="0.2 0 0" rpy="1.5707963267948966 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" velocity="1" effort="1"/>
  </joint>
</robot>
"""

def _expected_M(m, I, p):
    # Inertia tensor about the center of mass, as in geometry_msgs/Inertia
    return np.block([[np.array(I), m*rox.hat(p)], [-m*rox.hat(p), m*np.eye(3)]])

def _combined(m1, I1, p1, m2, I2, p2):
    # Two point-separated bodies combined, inertia about the combined center of mass
    m = m1 + m2
    p = (m1*np.array(p1) + m2*np.array(p2))/m
    I = np.array(I1, dtype=float) + np.array(I2, dtype=float)
    for mk, pk in ((m1, p1), (m2, p2)):
        d = np.array(pk) - p
        I += mk*(np.dot(d,d)*np.eye(3) - np.outer(d,d))
    return m, I, p

def test_urdf_inertia():
    from urdf_parser_py.urdf import URDF
    urdf_robot = URDF.from_xml_string(_inertia_urdf)
    # The base link has no inertia, so give it one to get a full M list
    urdf_robot.link_map["base_link"].inertial = urdf_robot.link_map["link_1a"].inertial
    robot = urdf._robot_from_urdf_robot(urdf_robot)

    np.testing.assert_allclose(robot.H, [[0, 0], [0, -1], [1, 0]], atol=1e-12)
    np.testing.assert_allclose(robot.P, [[0, 0.5, 0], [0, 0, 0], [0.5, 0, 0]], atol=1e-12)
    assert len(robot.M) == 3
    # Base link inertia, about its center of mass
    np.testing.assert_allclose(robot.M[0], _expected_M(1.0, np.eye(3)*0.001, np.zeros(3)), atol=1e-12)
    # link_1 and link_1a are merged through the fixed joint, about their combined center of mass
    np.testing.assert_allclose(robot.M[1], _expected_M(*_combined(2.0, np.diag([0.01, 0.02, 0.03]), [0.1, 0, 0],
                                                                 1.0, np.eye(3)*0.001, [0.3, 0, 0])), atol=1e-12)
    # Combined center of mass (2*0.1 + 1*0.3)/3, inertia shifted to it
    m, I, p = _combined(2.0, np.diag([0.01, 0.02, 0.03]), [0.1, 0, 0], 1.0, np.eye(3)*0.001, [0.3, 0, 0])
    np.testing.assert_allclose(p, [0.5/3, 0, 0])
    np.testing.assert_allclose(I, np.diag([0.011, 0.021 + 2*(0.1-0.5/3)**2 + (0.3-0.5/3)**2,
                                           0.031 + 2*(0.1-0.5/3)**2 + (0.3-0.5/3)**2]))
    # link_2 is rotated 90 degrees about x. M is in the base frame orientation at the zero configuration, like H and
    # P: the link z axis is the base -y axis, so izz becomes the base iyy, and the COM is 0.2 along base -y
    np.testing.assert_allclose(robot.M[2], _expected_M(3.0, np.diag([0.04, 0.06, 0.05]), [0, -0.2, 0]), atol=1e-12)
    # In product of exponentials form, the link_2 COM at the zero configuration is P[:,0] + P[:,1] + p_com. In the
    # URDF it is joint_2 at (0.5, 0, 0.5), plus 0.2 along the link_2 z axis, which is the base -y axis
    p_com_2 = np.array([robot.M[2][2,4], robot.M[2][0,5], robot.M[2][1,3]]) / robot.M[2][3,3]
    np.testing.assert_allclose(robot.P[:,0] + robot.P[:,1] + p_com_2, [0.5, -0.2, 0.5], atol=1e-12)

_rotated_fixed_link_urdf = _inertia_urdf.replace(
    '<origin xyz="0.3 0 0" rpy="0 0 0"/>', '<origin xyz="0.3 0 0" rpy="0 0 1.5707963267948966"/>').replace(
    '<inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>',
    '<inertia ixx="0.001" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.003"/>').replace(
    '<origin xyz="0 0 0" rpy="0 0 0"/>\n      <mass value="1.0"/>', '<origin xyz="0.1 0 0" rpy="0 0 0"/>\n      <mass value="1.0"/>')

def test_urdf_inertia_rotated_fixed_link():
    # A link merged through a rotated fixed joint is rotated into the base frame orientation
    from urdf_parser_py.urdf import URDF
    assert 'rpy="0 0 1.5707963267948966"' in _rotated_fixed_link_urdf
    urdf_robot = URDF.from_xml_string(_rotated_fixed_link_urdf)
    # The base link has no inertia, so give it one to get a full M list
    urdf_robot.link_map["base_link"].inertial = urdf_robot.link_map["link_2"].inertial
    robot = urdf._robot_from_urdf_robot(urdf_robot)
    # link_1a is rotated 90 degrees about z and 0.3 along x: its x axis is base y, and its COM is at (0.3, 0.1, 0)
    # relative to joint_1
    np.testing.assert_allclose(robot.M[1], _expected_M(*_combined(2.0, np.diag([0.01, 0.02, 0.03]), [0.1, 0, 0],
                                                                 1.0, np.diag([0.002, 0.001, 0.003]), [0.3, 0.1, 0])),
                               atol=1e-12)

def test_urdf_no_tool_rotation():
    # Without a rotation at the end of the chain there is no tool transform
    robot = urdf.robot_from_xml_string(_inertia_urdf.replace('rpy="1.5707963267948966 0 0"', 'rpy="0 0 0"'))
    assert robot.R_tool is None
    assert robot.p_tool is None

def test_urdf_tool_rotation():
    robot = urdf.robot_from_xml_string(_inertia_urdf)
    np.testing.assert_allclose(robot.R_tool, rox.rot([1, 0, 0], np.pi/2), atol=1e-12)
    np.testing.assert_allclose(robot.p_tool, np.zeros(3))
