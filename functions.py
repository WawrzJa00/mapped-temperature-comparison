import ansys.dpf.core as dpf

from enum import Enum
import numpy as np


def get_mesh_from_scoping(
    scoping,
    meshed_region,
    nodes_only=False,
    inclusive=False,
) -> dpf.MeshedRegion:
    """Retrieves mesh from scoping,
    containing elements if all nodes are in scoping.
    If inclusive is True also elements of whom at least one is in scoping.
    If nodes_only, retrieves the mesh with only nodes"""

    inclusive = 1 if inclusive else 0

    scoping_mesh = dpf.operators.mesh.from_scoping(
        scoping=scoping,
        mesh=meshed_region,
        inclusive=inclusive,
        nodes_only=nodes_only,
    ).outputs.mesh()

    return scoping_mesh


def get_CS_field(cs_id: int, sc: dpf.StreamsContainer) -> dpf.Field:
    """Get coordinate system field from a DPF coordinate system ID."""

    cs_field = dpf.operators.result.coordinate_system(
        cs_id=cs_id, streams_container=sc
    ).outputs.field()

    return cs_field


def get_CS_transformation(cs: dpf.Field) -> tuple[np.ndarray, np.ndarray]:
    """Get coordinate system transformation (translation and rotation) from a DPF coordinate system field."""

    translation = -np.array(cs.data[0][-3:])
    rotation = np.array(cs.data[0][:-3].reshape(3, 3))

    return translation, rotation


def translate_field(field: dpf.Field, translation: np.ndarray) -> dpf.Field:
    """Translates a DPF field by a given translation vector."""

    translated_field = field.deep_copy()
    translated_field.data = translated_field.data + translation

    return translated_field


def rotate_field(field: dpf.Field, rotation: np.ndarray) -> dpf.Field:
    """Rotates a DPF field by a given rotation matrix."""

    rotated_field = field.deep_copy()
    rotated_field.data = rotated_field.data @ rotation
    return rotated_field


def transform_mesh(mesh, translation=None, rotation=None):
    """Applies tranformations (translation and/or rotation) to the mesh"""
    # prevents in place rotation
    mesh = mesh.deep_copy()

    if translation is not None:
        mesh.nodes.coordinates_field = translate_field(
            mesh.nodes.coordinates_field, translation
        )

    if rotation is not None:
        mesh.nodes.coordinates_field = rotate_field(
            mesh.nodes.coordinates_field, rotation
        )

    return mesh


def rescope_field(field, scoping, filler=None):
    """Rescopes the field to get the data of given scoping"""
    return dpf.operators.scoping.rescope(
        fields=field,
        mesh_scoping=scoping,
        default_value=filler,
    ).outputs.fields_as_field()


def get_temperature(mesh_scoping, time_scoping, streams_container, mesh=None):
    """Simple temperature extraction dpf wrapper"""
    forces_op = dpf.operators.result.temperature(
        time_scoping=time_scoping,
        mesh_scoping=mesh_scoping,
        streams_container=streams_container,
        mesh=mesh,
    )

    return forces_op.outputs.fields_container()


class MappingMethods(str, Enum):
    """Enum of mapping methods used in map_data() function"""

    kriging = "kriging"
    point_cloud = "point_cloud"
    shape_function_volumes = "shape_function_volumes"
    shape_function_surfaces = "shape_function_surfaces"


def map_data(
    source_mesh,
    target_coorindates_field: dpf.Field,
    source_data: dpf.FieldsContainer,
    method: MappingMethods,
):
    """
    Mapping source_data from source_mesh on target_coordinates_field using chosen method.
    It ignores the outside nodes (unreliable mapping possible)
    and returns np.nan for points that mapping didn't succeed
    """

    map_op = dpf.Operator("mechanical_native_mapping::prepare::" + method)
    # source mesh
    map_op.connect(0, source_mesh)
    # target_mesh or target_mesh.nodes.coordinates_field
    # for points with no mesh, create field of coordinates
    map_op.connect(1, target_coorindates_field)
    # source_data unit
    map_op.connect(4, source_data[0].unit)
    # source_data location
    map_op.connect(5, source_data[0].location)
    # source_data dimensionality
    map_op.connect(6, source_data[0].dimensionality.dim[0])

    if method is MappingMethods.point_cloud:
        # Default is 'weighted_average'. 
        # Can also be 'ignore', 'projection', 'nearest_node'.
        map_op.connect(11, 'ignore')
    else:
        # ignore_outside_nodes
        map_op.connect(13, True)

    target_scoping = map_op.eval(6)
    outside_scoping = map_op.eval(8)
    outside_scoping.location = source_data[0].location

    if method is not MappingMethods.point_cloud:
        target_scoping = dpf.operators.scoping.intersect(
            scopingA=target_scoping, scopingB=outside_scoping
        ).outputs.scopingA_min_intersection()

    map_wf = dpf.Operator("mechanical_native_mapping::apply")
    for i in range(0, 5):
        map_wf.connect(i, map_op, i)

    map_wf.connect(5, source_data)
    map_wf.connect(6, target_scoping)

    mapped_data = map_wf.outputs.mapped_data()

    # returns np.nan for each point it couldn't map to
    mapped_data = dpf.operators.scoping.rescope_fc(
        fields_container=mapped_data,
        mesh_scoping=target_coorindates_field.scoping,
        default_value=np.nan,
    ).outputs.fields_container()

    return mapped_data
