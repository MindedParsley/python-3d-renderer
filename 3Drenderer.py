import OpenGL.GL as GL
import OpenGL.GLUT as GLUT
import OpenGL.GLU as GLU
import numpy
from numpy.linalg import inv, norm
import sys
from collections import defaultdict
import random
#some stuff

class Viewer(object):
    def __init__(self):
        """ Initialize the viewer. """
        self.init_interface()
        self.init_opengl()
        self.init_scene()
        self.init_interaction()
        init_primitives()

    def init_interface(self):
        """ initialize the window and register the render function """
        GLUT.glutInit()
        GLUT.glutInitDisplayMode(GLUT.GLUT_RGB)
        GLUT.glutInitWindowSize(640, 480)
        GLUT.glutCreateWindow(b"3D Modeller")
        GLUT.glutDisplayFunc(self.render)

    def init_opengl(self):
        """ initialize the opengl settings to render the scene """
        self.inverseModelView = numpy.identity(4)
        self.modelView = numpy.identity(4)

        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(GL.GL_BACK)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)

        GL.glEnable(GL.GL_LIGHT0)
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (0, 0, 1, 0))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_SPOT_DIRECTION, (0, 0, -1))

        GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
        GL.glEnable(GL.GL_COLOR_MATERIAL)
        GL.glClearColor(0.4, 0.4, 0.4, 0.0)

    def init_scene(self):
        """ initialize the scene object and initial scene """
        self.scene = Scene()
        self.create_sample_scene()

    def create_sample_scene(self):
        cube_node = Cube()
        cube_node.translate(2, 0, 2)
        cube_node.color_index = 2
        self.scene.add_node(cube_node)

        sphere_node = Sphere()
        sphere_node.translate(-2, 0, 2)
        sphere_node.color_index = 3
        self.scene.add_node(sphere_node)

        hierarchical_node = SnowFigure()
        hierarchical_node.translate(-2, 0, -2)
        self.scene.add_node(hierarchical_node)

    def init_interaction(self):
        """ init user interaction and callbacks """
        self.interaction = Interaction()
        self.interaction.register_callback('pick', self.pick)
        self.interaction.register_callback('move', self.move)
        self.interaction.register_callback('place', self.place)
        self.interaction.register_callback('rotate_color', self.rotate_color)
        self.interaction.register_callback('rotate', self.rotate)
        self.interaction.register_callback('rotate_free', self.rotate_free)
        self.interaction.register_callback('scale', self.scale)

    def main_loop(self):
        GLUT.glutMainLoop()

    def render(self):
        """ The render pass for the scene """
        self.init_view()

        GL.glEnable(GL.GL_LIGHTING)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        # Load the modelview matrix from the current state of the trackball
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        loc = self.interaction.translation
        GL.glTranslated(loc[0], loc[1], loc[2])
        GL.glMultMatrixf(self.interaction.trackball.matrix)

        # store the inverse of the current modelview.
        currentModelView = numpy.array(GL.glGetFloatv(GL.GL_MODELVIEW_MATRIX))
        self.modelView = numpy.transpose(currentModelView)
        self.inverseModelView = inv(numpy.transpose(currentModelView))

        # render the scene. This will call the render function for each object
        # in the scene
        self.scene.render()

        # draw the grid
        # If move-mode with an axis constraint is active and an object is selected,
        # draw a long axis line through the object's center in world space.
        try:
            if (getattr(self, 'interaction', None) is not None and
                ((self.interaction.move_mode and self.interaction.constrain_axis is not None) or
                 (self.interaction.rotation_mode and self.interaction.rotation_axis is not None)) and
                getattr(self.scene, 'selected_node', None) is not None):
                node = self.scene.selected_node
                # object center in local space
                center = numpy.array(node.aabb.center)
                # world position from node translation matrix
                world_pos = numpy.dot(node.translation_matrix, numpy.append(center, 1.0))[:3]
                if self.interaction.move_mode:
                    axis = self.interaction.constrain_axis
                else:  # rotation_mode
                    axis = self.interaction.rotation_axis
                axis_vec = numpy.zeros(3)
                axis_vec[axis] = 1.0
                length = 50.0
                p0 = world_pos - axis_vec * length
                p1 = world_pos + axis_vec * length
                GL.glDisable(GL.GL_LIGHTING)
                GL.glLineWidth(3.0)
                # color per axis
                col = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)][axis]
                GL.glColor3f(col[0], col[1], col[2])
                GL.glBegin(GL.GL_LINES)
                GL.glVertex3f(p0[0], p0[1], p0[2])
                GL.glVertex3f(p1[0], p1[1], p1[2])
                GL.glEnd()
                GL.glLineWidth(1.0)
        except Exception:
            print("Error occurred while rendering axis lines")

        GL.glDisable(GL.GL_LIGHTING)
        # ensure the world grid uses a fixed neutral color so guide overlays
        # (axes/lines) don't change its appearance
        GL.glColor3f(0.25, 0.25, 0.25)
        GL.glCallList(G_OBJ_PLANE)
        GL.glPopMatrix()

        # draw overlay text (mode / axis) in screen space
        try:
            xSize, ySize = GLUT.glutGet(GLUT.GLUT_WINDOW_WIDTH), GLUT.glutGet(GLUT.GLUT_WINDOW_HEIGHT)

            # switch to projection for 2D overlay
            GL.glMatrixMode(GL.GL_PROJECTION)
            GL.glPushMatrix()
            GL.glLoadIdentity()
            GL.glOrtho(0, xSize, 0, ySize, -1, 1)

            GL.glMatrixMode(GL.GL_MODELVIEW)
            GL.glPushMatrix()
            GL.glLoadIdentity()

            # prepare text
            overlay = ''
            if getattr(self, 'interaction', None) is not None:
                if self.interaction.move_mode:
                    axis = self.interaction.constrain_axis
                    if axis is None:
                        overlay = 'Move mode: free (press X/Y/Z to constrain)'
                    else:
                        overlay = 'Move mode: locked to ' + ('XYZ'[axis])
                elif self.interaction.rotation_mode:
                    axis = self.interaction.rotation_axis
                    if axis is None:
                        overlay = 'Rotation mode: free (press X/Y/Z to constrain)'
                    else:
                        overlay = 'Rotation mode: locked to ' + ('XYZ'[axis])

            if overlay:
                # draw shadow
                GL.glColor3f(0.0, 0.0, 0.0)
                GL.glRasterPos2f(11, ySize - 21)
                for ch in overlay:
                    GLUT.glutBitmapCharacter(GLUT.GLUT_BITMAP_HELVETICA_18, ord(ch))
                # draw foreground
                GL.glColor3f(1.0, 1.0, 1.0)
                GL.glRasterPos2f(10, ySize - 20)
                for ch in overlay:
                    GLUT.glutBitmapCharacter(GLUT.GLUT_BITMAP_HELVETICA_18, ord(ch))

            # restore matrices
            GL.glPopMatrix()
            GL.glMatrixMode(GL.GL_PROJECTION)
            GL.glPopMatrix()
            GL.glMatrixMode(GL.GL_MODELVIEW)
        except Exception:
            pass

        # draw a small gimbal (XYZ axes) in the top-right corner
        try:
            xSize, ySize = GLUT.glutGet(GLUT.GLUT_WINDOW_WIDTH), GLUT.glutGet(GLUT.GLUT_WINDOW_HEIGHT)
            size = min(120, int(min(xSize, ySize) * 0.25))
            margin = 10

            # save current viewport
            prev_viewport = GL.glGetIntegerv(GL.GL_VIEWPORT)

            # set small viewport in top-right
            GL.glViewport(xSize - size - margin, ySize - size - margin, size, size)

            # set projection for gimbal
            GL.glMatrixMode(GL.GL_PROJECTION)
            GL.glPushMatrix()
            GL.glLoadIdentity()
            GLU.gluPerspective(40.0, 1.0, 0.1, 100.0)

            # modelview: place camera and apply trackball rotation only
            GL.glMatrixMode(GL.GL_MODELVIEW)
            GL.glPushMatrix()
            GL.glLoadIdentity()
            GL.glTranslatef(0.0, 0.0, -3.0)
            # apply rotation from trackball matrix (4x4)
            try:
                GL.glMultMatrixf(self.interaction.trackball.matrix)
            except Exception:
                pass

            GL.glDisable(GL.GL_LIGHTING)
            GL.glLineWidth(3.0)
            GL.glBegin(GL.GL_LINES)
            # X axis - red
            GL.glColor3f(1.0, 0.0, 0.0)
            GL.glVertex3f(0.0, 0.0, 0.0)
            GL.glVertex3f(1.0, 0.0, 0.0)
            # Y axis - green
            GL.glColor3f(0.0, 1.0, 0.0)
            GL.glVertex3f(0.0, 0.0, 0.0)
            GL.glVertex3f(0.0, 1.0, 0.0)
            # Z axis - blue
            GL.glColor3f(0.0, 0.0, 1.0)
            GL.glVertex3f(0.0, 0.0, 0.0)
            GL.glVertex3f(0.0, 0.0, 1.0)
            GL.glEnd()
            GL.glLineWidth(1.0)

            # restore matrices and viewport
            GL.glPopMatrix()
            GL.glMatrixMode(GL.GL_PROJECTION)
            GL.glPopMatrix()
            GL.glMatrixMode(GL.GL_MODELVIEW)
            GL.glViewport(prev_viewport[0], prev_viewport[1], prev_viewport[2], prev_viewport[3])
        except Exception:
            pass

        # flush the buffers so that the scene can be drawn
        GL.glFlush()

    def init_view(self):
        """ initialize the projection matrix """
        xSize, ySize = GLUT.glutGet(GLUT.GLUT_WINDOW_WIDTH), GLUT.glutGet(GLUT.GLUT_WINDOW_HEIGHT)
        aspect_ratio = float(xSize) / float(ySize)

        # load the projection matrix. Always the same
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()

        GL.glViewport(0, 0, xSize, ySize)
        GLU.gluPerspective(70, aspect_ratio, 0.1, 1000.0)
        GL.glTranslated(0, 0, -15)
        
    def get_ray(self, x, y):
        """ 
        Generate a ray beginning at the near plane, in the direction that
        the x, y coordinates are facing 

        Consumes: x, y coordinates of mouse on screen 
        Return: start, direction of the ray 
        """
        self.init_view()

        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()

        # get two points on the line.
        start = numpy.array(GLU.gluUnProject(x, y, 0.001))
        end = numpy.array(GLU.gluUnProject(x, y, 0.999))

        # convert those points into a ray
        direction = end - start
        direction = direction / norm(direction)

        return (start, direction)

    def pick(self, x, y):
        """ Execute pick of an object. Selects an object in the scene. """
        start, direction = self.get_ray(x, y)
        self.scene.pick(start, direction, self.modelView)

    def move(self, x, y, axis=None):
        """ Execute a move command on the scene. Optional `axis` locks movement. """
        start, direction = self.get_ray(x, y)
        self.scene.move_selected(start, direction, self.inverseModelView, axis=axis)

    def rotate_color(self, forward):
        """ 
        Rotate the color of the selected Node. 
        Boolean 'forward' indicates direction of rotation. 
        """
        self.scene.rotate_selected_color(forward)

    def scale(self, up):
        """ Scale the selected Node. Boolean up indicates scaling larger."""
        self.scene.scale_selected(up)

    def rotate(self, axis, angle):
        """ Rotate the selected Node around the specified axis by the given angle."""
        self.scene.rotate_selected(axis, angle)

    def rotate_free(self, dx, dy):
        """ Rotate the selected Node freely based on mouse movement."""
        self.scene.rotate_selected_free(dx, dy)

    def place(self, shape, x, y):
        """ Execute a placement of a new primitive into the scene. """
        start, direction = self.get_ray(x, y)
        self.scene.place(shape, start, direction, self.inverseModelView)

class Scene(object):

    # the default depth from the camera to place an object at
    PLACE_DEPTH = 10.0

    def __init__(self):
        # The scene keeps a list of nodes that are displayed
        self.node_list = list()
        # Keep track of the currently selected node.
        # Actions may depend on whether or not something is selected
        self.selected_node = None

    def add_node(self, node):
        """ Add a new node to the scene """
        self.node_list.append(node)

    def render(self):
        """ Render the scene. """
        for node in self.node_list:
            node.render()
            
    def rotate_selected_color(self, forwards):
        """ Rotate the color of the currently selected node """
        if self.selected_node is None: return
        self.selected_node.rotate_color(forwards)
        
    def scale_selected(self, up):
        """ Scale the current selection """
        if self.selected_node is None: return
        self.selected_node.scale(up)
        
    def rotate_selected(self, axis, angle):
        """ Rotate the current selection around the specified axis """
        if self.selected_node is None: return
        self.selected_node.rotate(axis, angle)
        
    def rotate_selected_free(self, dx, dy):
        """ Rotate the current selection freely """
        if self.selected_node is None: return
        self.selected_node.rotate_free(dx, dy)
        
    def move_selected(self, start, direction, inv_modelview, axis=None):
        """ 
        Move the selected node, if there is one.
            
        Consume: 
        start, direction describes the Ray to move to
        mat is the modelview matrix for the scene 
        """
        if self.selected_node is None: return

        # Find the current depth and location of the selected node
        node = self.selected_node
        depth = node.depth
        oldloc = node.selected_loc

        # The new location of the node is the same depth along the new ray
        newloc = (start + direction * depth)

        # transform the translation with the modelview matrix (camera->world)
        translation_cam = newloc - oldloc
        pre_tran = numpy.array([translation_cam[0], translation_cam[1], translation_cam[2], 0])
        translation_world = inv_modelview.dot(pre_tran)

        # apply axis constraint in world space if provided: 0->X,1->Y,2->Z
        if axis is not None:
            for i in range(3):
                if i != axis:
                    translation_world[i] = 0.0

        # translate the node and track its location
        node.translate(translation_world[0], translation_world[1], translation_world[2])
        node.selected_loc = newloc
        
    def place(self, shape, start, direction, inv_modelview):
        """ 
        Place a new node.
            
        Consume:  
        shape the shape to add
        start, direction describes the Ray to move to
        inv_modelview is the inverse modelview matrix for the scene 
        """
        new_node = Cube()
        if shape == 'sphere': new_node = Sphere()
        elif shape == 'cube': new_node = Cube()
        elif shape == 'figure': new_node = SnowFigure()

        self.add_node(new_node)

        # place the node at the cursor in camera-space
        translation = (start + direction * self.PLACE_DEPTH)

        # convert the translation to world-space
        pre_tran = numpy.array([translation[0], translation[1], translation[2], 1])
        translation = inv_modelview.dot(pre_tran)

        new_node.translate(translation[0], translation[1], translation[2])

    def pick(self, start, direction, mat):
        """ 
        Execute selection.
            
        start, direction describe a Ray. 
        mat is the inverse of the current modelview matrix for the scene.
        """
        if self.selected_node is not None:
            self.selected_node.select(False)
            self.selected_node = None

        # Keep track of the closest hit.
        mindist = sys.maxsize
        closest_node = None
        for node in self.node_list:
            hit, distance = node.pick(start, direction, mat)
            if hit and distance < mindist:
                mindist, closest_node = distance, node

        # If we hit something, keep track of it.
        if closest_node is not None:
            closest_node.select()
            closest_node.depth = mindist
            closest_node.selected_loc = start + direction * mindist
            self.selected_node = closest_node

class Node(object):
    """ Base class for scene elements """
    def __init__(self):
        self.color_index = random.randint(color.MIN_COLOR, color.MAX_COLOR)
        self.aabb = AABB([0.0, 0.0, 0.0], [0.5, 0.5, 0.5])
        self.translation_matrix = numpy.identity(4)
        self.rotation_matrix = numpy.identity(4)
        self.scaling_matrix = numpy.identity(4)
        self.selected = False

    def render(self):
        """ renders the item to the screen """
        GL.glPushMatrix()
        GL.glMultMatrixf(numpy.transpose(self.translation_matrix))
        GL.glMultMatrixf(numpy.transpose(self.rotation_matrix))
        GL.glMultMatrixf(self.scaling_matrix)
        cur_color = color.COLORS[self.color_index]
        GL.glColor3f(cur_color[0], cur_color[1], cur_color[2])
        if self.selected:  # emit light if the node is selected
            GL.glMaterialfv(GL.GL_FRONT, GL.GL_EMISSION, [0.3, 0.3, 0.3])

        self.render_self()

        if self.selected:
            GL.glMaterialfv(GL.GL_FRONT, GL.GL_EMISSION, [0.0, 0.0, 0.0])
        GL.glPopMatrix()

    def render_self(self):
        raise NotImplementedError(
            "The Abstract Node Class doesn't define 'render_self'")

    def pick(self, start, direction, mat):
        """ 
        Return whether or not the ray hits the object

        Consume:  
        start, direction form the ray to check
        mat is the modelview matrix to transform the ray by 
        """

        # transform the modelview matrix by the current translation
        newmat = numpy.dot(
            numpy.dot(mat, self.translation_matrix), 
            numpy.linalg.inv(self.scaling_matrix)
        )
        results = self.aabb.ray_hit(start, direction, newmat)
        return results

    def select(self, select=None):
       """ Toggles or sets selected state """
       if select is not None:
           self.selected = select
       else:
           self.selected = not self.selected
           
    def rotate_color(self, forwards):
        self.color_index += 1 if forwards else -1
        if self.color_index > color.MAX_COLOR:
            self.color_index = color.MIN_COLOR
        if self.color_index < color.MIN_COLOR:
            self.color_index = color.MAX_COLOR

    def scale(self, up):
        s =  1.1 if up else 0.9
        self.scaling_matrix = numpy.dot(self.scaling_matrix, scaling([s, s, s]))
        self.aabb.scale(s)

    def translate(self, x, y, z):
        self.translation_matrix = numpy.dot(
            self.translation_matrix, 
            translation([x, y, z]))

    def rotate(self, axis, angle):
        """ Rotate the node around the specified axis by the given angle (in radians) """
        if axis == 0:  # X axis
            rot_matrix = numpy.array([
                [1, 0, 0, 0],
                [0, numpy.cos(angle), -numpy.sin(angle), 0],
                [0, numpy.sin(angle), numpy.cos(angle), 0],
                [0, 0, 0, 1]
            ])
        elif axis == 1:  # Y axis
            rot_matrix = numpy.array([
                [numpy.cos(angle), 0, numpy.sin(angle), 0],
                [0, 1, 0, 0],
                [-numpy.sin(angle), 0, numpy.cos(angle), 0],
                [0, 0, 0, 1]
            ])
        elif axis == 2:  # Z axis
            rot_matrix = numpy.array([
                [numpy.cos(angle), -numpy.sin(angle), 0, 0],
                [numpy.sin(angle), numpy.cos(angle), 0, 0],
                [0, 0, 1, 0],
                [0, 0, 0, 1]
            ])
        else:
            return  # Invalid axis
        
        self.rotation_matrix = numpy.dot(rot_matrix, self.rotation_matrix)

    def rotate_free(self, dx, dy):
        """ Rotate the node freely based on mouse dx, dy """
        sensitivity = 0.01
        rot_x = numpy.array([[1, 0, 0, 0],
                             [0, numpy.cos(dx * sensitivity), -numpy.sin(dx * sensitivity), 0],
                             [0, numpy.sin(dx * sensitivity), numpy.cos(dx * sensitivity), 0],
                             [0, 0, 0, 1]])
        rot_y = numpy.array([[numpy.cos(dy * sensitivity), 0, numpy.sin(dy * sensitivity), 0],
                             [0, 1, 0, 0],
                             [-numpy.sin(dy * sensitivity), 0, numpy.cos(dy * sensitivity), 0],
                             [0, 0, 0, 1]])
        self.rotation_matrix = numpy.dot(rot_y, numpy.dot(rot_x, self.rotation_matrix))

class Primitive(Node):
    def __init__(self):
        super(Primitive, self).__init__()
        self.call_list = None

    def render_self(self):
        GL.glCallList(self.call_list)


class Sphere(Primitive):
    """ Sphere primitive """
    def __init__(self):
        super(Sphere, self).__init__()
        self.call_list = G_OBJ_SPHERE
        self.aabb = AABB([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])


class Cube(Primitive):
    """ Cube primitive """
    def __init__(self):
        super(Cube, self).__init__()
        self.call_list = G_OBJ_CUBE
        self.aabb = AABB([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])

class HierarchicalNode(Node):
    def __init__(self):
        super(HierarchicalNode, self).__init__()
        self.child_nodes = []

    def render_self(self):
        for child in self.child_nodes:
            child.render()
            
class SnowFigure(HierarchicalNode):
    def __init__(self):
        super(SnowFigure, self).__init__()
        self.child_nodes = [Sphere(), Sphere(), Sphere()]
        self.child_nodes[0].translate(0, -0.6, 0) # scale 1.0
        self.child_nodes[1].translate(0, 0.1, 0)
        self.child_nodes[1].scaling_matrix = numpy.dot(
            self.scaling_matrix, scaling([0.8, 0.8, 0.8]))
        self.child_nodes[2].translate(0, 0.75, 0)
        self.child_nodes[2].scaling_matrix = numpy.dot(
            self.scaling_matrix, scaling([0.7, 0.7, 0.7]))
        for child_node in self.child_nodes:
            child_node.color_index = color.MIN_COLOR
        self.aabb = AABB([0.0, 0.0, 0.0], [0.5, 1.1, 0.5])

class Interaction(object):
    def __init__(self):
        """ Handles user interaction """
        # currently pressed mouse button
        self.pressed = None
        # the current location of the camera
        self.translation = [0, 0, 0, 0]
        # the trackball to calculate rotation
        self.trackball = Trackball(theta = -25, distance=15)
        # the current mouse location
        self.mouse_loc = (0, 0)
        # Unsophisticated callback mechanism
        self.callbacks = defaultdict(list)
        # move/grab mode and axis constraint (None or 0/1/2 for x/y/z)
        self.move_mode = False
        self.constrain_axis = None
        # rotation mode and axis constraint
        self.rotation_mode = False
        self.rotation_axis = None

        self.register()

    def register(self):
        """ register callbacks with glut """
        GLUT.glutMouseFunc(self.handle_mouse_button)
        GLUT.glutMotionFunc(self.handle_mouse_move)
        GLUT.glutKeyboardFunc(self.handle_keystroke)
        GLUT.glutSpecialFunc(self.handle_keystroke)

   # class Interaction 
    def translate(self, x, y, z):
        """ translate the camera """
        self.translation[0] += x
        self.translation[1] += y
        self.translation[2] += z

    def handle_mouse_button(self, button, mode, x, y):
        """ Called when the mouse button is pressed or released """
        xSize, ySize = GLUT.glutGet(GLUT.GLUT_WINDOW_WIDTH), GLUT.glutGet(GLUT.GLUT_WINDOW_HEIGHT)
        y = ySize - y  # invert the y coordinate because OpenGL is inverted
        self.mouse_loc = (x, y)

        if mode == GLUT.GLUT_DOWN:
            self.pressed = button
            if button == GLUT.GLUT_RIGHT_BUTTON:
                pass
            elif button == GLUT.GLUT_LEFT_BUTTON:  # pick
                self.trigger('pick', x, y)
            elif button == 3:  # scroll up
                self.translate(0, 0, 1.0)
            elif button == 4:  # scroll up
                self.translate(0, 0, -1.0)
        else:  # mouse button release
            self.pressed = None
            # if left button released, exit grab/move mode and rotation mode
            if button == GLUT.GLUT_LEFT_BUTTON:
                self.move_mode = False
                self.constrain_axis = None
                self.rotation_mode = False
                self.rotation_axis = None
        GLUT.glutPostRedisplay()

    def handle_mouse_move(self, x, screen_y):
        """ Called when the mouse is moved """
        xSize, ySize = GLUT.glutGet(GLUT.GLUT_WINDOW_WIDTH), GLUT.glutGet(GLUT.GLUT_WINDOW_HEIGHT)
        y = ySize - screen_y  # invert the y coordinate because OpenGL is inverted
        if self.pressed is not None:
            dx = x - self.mouse_loc[0]
            dy = y - self.mouse_loc[1]
            if self.pressed == GLUT.GLUT_RIGHT_BUTTON:
                self.translate(dx/60.0, dy/60.0, 0)
            elif self.pressed == GLUT.GLUT_LEFT_BUTTON:
                # If we're in move/grab mode and an axis is set, forward it
                if self.move_mode:
                    self.trigger('move', x, y, axis=self.constrain_axis)
                elif self.rotation_mode:
                    dx = x - self.mouse_loc[0]
                    dy = y - self.mouse_loc[1]
                    if self.rotation_axis is None:
                        self.trigger('rotate_free', dx, dy)
                    else:
                        angle = (dx + dy) * 0.01
                        self.trigger('rotate', self.rotation_axis, angle)
                else:
                    self.trigger('move', x, y)
            elif self.pressed == GLUT.GLUT_MIDDLE_BUTTON:
                if self.trackball is not None:
                    self.trackball.drag_to(self.mouse_loc[0], self.mouse_loc[1], dx, dy)
            else:
                pass
            GLUT.glutPostRedisplay()
        self.mouse_loc = (x, y)

    def handle_keystroke(self, key, x, screen_y):
        """ Called on keyboard input from the user """
        xSize, ySize = GLUT.glutGet(GLUT.GLUT_WINDOW_WIDTH), GLUT.glutGet(GLUT.GLUT_WINDOW_HEIGHT)
        y = ySize - screen_y
        # normalize ascii key input (special keys are integers)
        ascii_key = None
        if isinstance(key, bytes):
            try:
                ascii_key = key.decode('utf-8').lower()
            except Exception:
                ascii_key = None
        elif isinstance(key, str):
            ascii_key = key.lower()

        if ascii_key == 's':
            self.trigger('place', 'sphere', x, y)
        elif ascii_key == 'c':
            self.trigger('place', 'cube', x, y)
        elif ascii_key == 'f':
            self.trigger('place', 'figure', x, y)
        elif ascii_key == 'g':
            # enter grab/move mode; axis will be set by pressing x/y/z
            self.move_mode = True
            self.constrain_axis = None
        elif ascii_key == 'r':
            # enter rotation mode; axis will be set by pressing x/y/z
            self.rotation_mode = True
            self.rotation_axis = None
        elif ascii_key in ('x', 'y', 'z'):
            if self.move_mode:
                self.constrain_axis = {'x': 0, 'y': 1, 'z': 2}[ascii_key]
            elif self.rotation_mode:
                self.rotation_axis = {'x': 0, 'y': 1, 'z': 2}[ascii_key]
        elif key == GLUT.GLUT_KEY_UP:
            self.trigger('scale', up=True)
        elif key == GLUT.GLUT_KEY_DOWN:
            self.trigger('scale', up=False)
        elif key == GLUT.GLUT_KEY_LEFT:
            self.trigger('rotate_color', forward=True)
        elif key == GLUT.GLUT_KEY_RIGHT:
            self.trigger('rotate_color', forward=False)
        GLUT.glutPostRedisplay()
    
    def register_callback(self, name, func):
        self.callbacks[name].append(func)

    def trigger(self, name, *args, **kwargs):
        for func in self.callbacks[name]:
            func(*args, **kwargs)
            
def scaling(scale):
    s = numpy.identity(4)
    s[0, 0] = scale[0]
    s[1, 1] = scale[1]
    s[2, 2] = scale[2]
    s[3, 3] = 1
    return s

def translation(displacement):
    t = numpy.identity(4)
    t[0, 3] = displacement[0]
    t[1, 3] = displacement[1]
    t[2, 3] = displacement[2]
    return t

# Missing classes and functions

class color:
    MIN_COLOR = 0
    MAX_COLOR = 7
    COLORS = [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
        (0, 0, 0),
    ]

class Trackball:
    def __init__(self, theta=-25, distance=15):
        self.theta = theta
        self.distance = distance
        self.matrix = numpy.identity(4)

    def drag_to(self, x, y, dx, dy):
        sensitivity = 0.01
        rot_x = numpy.array([[1, 0, 0, 0],
                             [0, numpy.cos(dx * sensitivity), -numpy.sin(dx * sensitivity), 0],
                             [0, numpy.sin(dx * sensitivity), numpy.cos(dx * sensitivity), 0],
                             [0, 0, 0, 1]])
        rot_y = numpy.array([[numpy.cos(dy * sensitivity), 0, numpy.sin(dy * sensitivity), 0],
                             [0, 1, 0, 0],
                             [-numpy.sin(dy * sensitivity), 0, numpy.cos(dy * sensitivity), 0],
                             [0, 0, 0, 1]])
        self.matrix = numpy.dot(rot_y, numpy.dot(rot_x, self.matrix))

class AABB:
    def __init__(self, center, size):
        self.center = numpy.array(center)
        self.size = numpy.array(size)

    def ray_hit(self, start, direction, mat):
        # transform ray by inverse mat
        inv_mat = numpy.linalg.inv(mat)
        start_local = numpy.dot(inv_mat, numpy.append(start, 1))[:3]
        direction_local = numpy.dot(inv_mat, numpy.append(direction, 0))[:3]
        
        # AABB bounds
        min_bound = self.center - self.size / 2
        max_bound = self.center + self.size / 2
        
        tmin = -float('inf')
        tmax = float('inf')
        
        for i in range(3):
            if direction_local[i] != 0:
                t1 = (min_bound[i] - start_local[i]) / direction_local[i]
                t2 = (max_bound[i] - start_local[i]) / direction_local[i]
                tmin = max(tmin, min(t1, t2))
                tmax = min(tmax, max(t1, t2))
            else:
                if start_local[i] < min_bound[i] or start_local[i] > max_bound[i]:
                    return False, 0
        
        if tmin > tmax:
            return False, 0
        
        if tmin < 0:
            if tmax < 0:
                return False, 0
            return True, tmax
        
        return True, tmin

    def scale(self, s):
        self.size *= s

G_OBJ_PLANE = 1
G_OBJ_SPHERE = 2
G_OBJ_CUBE = 3

def init_primitives():
    GL.glNewList(G_OBJ_PLANE, GL.GL_COMPILE)
    GL.glBegin(GL.GL_QUADS)
    GL.glVertex3f(-10, -10, 0)
    GL.glVertex3f(10, -10, 0)
    GL.glVertex3f(10, 10, 0)
    GL.glVertex3f(-10, 10, 0)
    GL.glEnd()
    GL.glEndList()
    GL.glNewList(G_OBJ_SPHERE, GL.GL_COMPILE)
    GLUT.glutSolidSphere(0.5, 20, 20)
    GL.glEndList()
    GL.glNewList(G_OBJ_CUBE, GL.GL_COMPILE)
    GLUT.glutSolidCube(1.0)
    GL.glEndList()

if __name__ == "__main__":
    viewer = Viewer()
    viewer.main_loop()