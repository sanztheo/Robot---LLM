import mujoco
import mujoco.viewer

# Créer un modèle XML simple avec un plan, un cube et un bras robotique
xml = """
<mujoco>
  <option gravity="0 0 -9.8"/>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1=".1 .2 .3" rgb2=".2 .3 .4"/>
    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance=".2"/>
  </asset>

  <worldbody>
    <light name="light" pos="0 0 3"/>
    <camera name="camera" pos="2 -2 2" xyaxes="1 1 0 -0.5 0.5 1"/>

    <!-- Plan au sol -->
    <geom name="floor" type="plane" size="2 2 0.1" material="grid"/>

    <!-- Cube qui tombe -->
    <body name="cube" pos="0 0 1">
      <freejoint/>
      <geom name="cube_geom" type="box" size="0.1 0.1 0.1" rgba="1 0 0 1" mass="1"/>
    </body>

    <!-- Bras robotique simple (3 joints) -->
    <body name="robot_base" pos="0.5 0 0.2">
      <geom name="base" type="cylinder" size="0.05 0.1" rgba="0.5 0.5 0.5 1"/>

      <body name="link1" pos="0 0 0.1">
        <joint name="joint1" type="hinge" axis="0 0 1" range="-180 180"/>
        <geom name="link1_geom" type="cylinder" size="0.03 0.2" rgba="0 0.5 1 1"/>

        <body name="link2" pos="0 0 0.2">
          <joint name="joint2" type="hinge" axis="0 1 0" range="-90 90"/>
          <geom name="link2_geom" type="box" size="0.03 0.03 0.15" rgba="0 1 0.5 1"/>

          <body name="link3" pos="0 0 0.15">
            <joint name="joint3" type="hinge" axis="0 1 0" range="-90 90"/>
            <geom name="link3_geom" type="box" size="0.02 0.02 0.1" rgba="1 0.5 0 1"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="motor1" joint="joint1" gear="1"/>
    <motor name="motor2" joint="joint2" gear="1"/>
    <motor name="motor3" joint="joint3" gear="1"/>
  </actuator>
</mujoco>
"""

# Charger le modèle
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

# Lancer la simulation avec visualisation interactive
print("🚀 Lancement de la simulation MuJoCo...")
print("📝 Utilisez la souris pour contrôler la caméra:")
print("   - Clic gauche + déplacer : Rotation")
print("   - Clic droit + déplacer : Zoom")
print("   - Clic molette + déplacer : Translation")
print("   - Double-clic : Sélectionner un objet")
print("   - Espace : Pause/Lecture")
print("   - Ctrl+R : Reset simulation")
print("\nFermez la fenêtre pour terminer.")

# Simulation interactive avec visualisation
viewer = mujoco.viewer.launch(model, data)

print("\n✅ Simulation terminée !")
