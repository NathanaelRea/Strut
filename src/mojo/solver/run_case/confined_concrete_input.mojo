from std.math import sqrt

from json_native import JsonDocument, JsonValueTag
from materials.uniaxial.confined_concrete01 import (
    ConfinedConcreteParameters,
    ConfinedTransverseSteel,
    confined_concrete_envelope,
)
from materials.uniaxial.core import UniMaterialDef
from tag_types import UniMaterialTypeTag


@fieldwise_init
struct _ConfinedConcreteArguments:
    var node: Int
    var length: Int
    var position: Int

    def number(mut self, doc: JsonDocument) raises -> Float64:
        if self.position >= self.length:
            raise Error("Missing ConfinedConcrete01 numeric argument")
        var argument = doc.array_item(self.node, self.position)
        self.position += 1
        if doc.node_tag(argument) != JsonValueTag.Number:
            raise Error("Expected ConfinedConcrete01 numeric argument")
        return doc.node_number(argument)

    def word(mut self, doc: JsonDocument) raises -> String:
        if self.position >= self.length:
            raise Error("Missing ConfinedConcrete01 section or option")
        var argument = doc.array_item(self.node, self.position)
        self.position += 1
        if doc.node_tag(argument) != JsonValueTag.String:
            raise Error("Expected ConfinedConcrete01 section or option")
        return doc.node_text(argument)

    def reinforcement(
        mut self, doc: JsonDocument, length: Float64
    ) raises -> ConfinedTransverseSteel:
        return ConfinedTransverseSteel(
            length,
            self.number(doc),
            self.number(doc),
            self.number(doc),
            self.number(doc),
            self.number(doc),
            self.number(doc),
        )


def read_confined_concrete(doc: JsonDocument, node: Int) raises -> UniMaterialDef:
    var arguments = doc.object_find(node, "args")
    if arguments < 0 or doc.node_tag(arguments) != JsonValueTag.Array:
        raise Error("ConfinedConcrete01 requires an args array")
    var inputs = _ConfinedConcreteArguments(arguments, doc.node_len(arguments), 0)
    var shape = inputs.word(doc)
    var section: Int
    if shape == "S1" or shape == "s1":
        section = 1
    elif shape == "S2" or shape == "s2":
        section = 2
    elif shape == "S3" or shape == "s3":
        section = 3
    elif shape == "S4a" or shape == "s4a":
        section = 41
    elif shape == "S4b" or shape == "s4b":
        section = 42
    elif shape == "S5" or shape == "s5":
        section = 5
    elif shape == "C" or shape == "c":
        section = 6
    elif shape == "R" or shape == "r":
        section = 7
    else:
        raise Error("Unknown ConfinedConcrete01 section " + shape)

    var strength = abs(inputs.number(doc))
    var modulus = inputs.number(doc)
    var params = ConfinedConcreteParameters(
        section, strength, 1.0, modulus, 0, 0.0, 0.05, 0, 0.0, 0.0, False, False, 1.0e-6, 500
    )
    var ultimate = inputs.word(doc)
    if ultimate == "-scott" or ultimate == "-Scott":
        params.ultimate_mode = 1
    else:
        if ultimate == "-gamma":
            params.ultimate_mode = 2
        params.ultimate = abs(inputs.number(doc))
    var poisson = inputs.word(doc)
    if poisson == "-varub" or poisson == "-varUB":
        params.poisson_mode = 1
    elif poisson == "-varnoub" or poisson == "-varNoUB":
        params.poisson_mode = 2
    else:
        params.poisson = inputs.number(doc)

    var first_length = inputs.number(doc) / 2.0
    var lengths = List[Float64]()
    if section == 2 or section == 3:
        lengths.append(first_length * sqrt(2.0) / 2.0)
    elif section == 5 or section == 42:
        lengths.append(first_length)
    if section == 41 or section == 42 or section == 7:
        lengths.append(inputs.number(doc) / 2.0)
    if section == 41:
        lengths.append(first_length)
        lengths.append(inputs.number(doc) / 2.0)
    var external = inputs.reinforcement(doc, first_length)
    var steel: List[ConfinedTransverseSteel] = [external]
    for i in range(len(lengths)):
        var internal = external
        internal.half_length = lengths[i]
        if section == 2:
            internal.area = external.area * sqrt(2.0) / 2.0 / 2.0
            internal.inertia = 0.0
        steel.append(internal)
    params.longitudinal_diameter = inputs.number(doc)

    while inputs.position < inputs.length:
        var option = inputs.word(doc)
        if option == "-stRatio":
            params.strength_ratio = inputs.number(doc)
            if params.strength_ratio < 0.0 or params.strength_ratio > 1.0:
                raise Error("ConfinedConcrete01 -stRatio must lie between zero and one")
        elif option == "-epscuLimit":
            params.ultimate_limit = inputs.number(doc)
        elif option == "-internal" or option == "-internalT":
            if section != 2 and section != 3 and section != 5 and section != 41 and section != 42:
                raise Error("ConfinedConcrete01 -internal requires S2, S3, S4a, S4b, or S5")
            var index = len(steel) - 1
            var length = steel[index].half_length
            var internal = inputs.reinforcement(doc, length)
            if section == 2:
                internal.area = internal.diameter * sqrt(2.0) / 2.0 / 2.0
                internal.inertia = 0.0
            steel[index] = internal
        elif option == "-wrap":
            var cover = inputs.number(doc)
            var area = inputs.number(doc)
            var spacing = inputs.number(doc)
            var yield_stress = inputs.number(doc)
            var elastic_modulus = inputs.number(doc)
            var wrap = ConfinedTransverseSteel(
                steel[0].half_length + steel[0].diameter / 2.0 + cover,
                0.0,
                spacing,
                yield_stress,
                elastic_modulus,
                1.0,
                1.0,
            )
            wrap.area = area
            steel.append(wrap)
            if section == 7:
                var other = wrap
                other.half_length = steel[1].half_length + steel[1].diameter / 2.0 + cover
                steel.append(other)
        elif option == "-gravel":
            params.gravel = True
        elif option == "-silica":
            params.silica = True
        elif option == "-tol":
            params.tolerance = inputs.number(doc)
        elif option == "-maxNumIter":
            params.max_iterations = Int(inputs.number(doc))
        else:
            raise Error("Unknown ConfinedConcrete01 option " + option)

    var envelope, tangent, peak_strain, ultimate_strain = confined_concrete_envelope(params, steel)
    var definition = UniMaterialDef(
        UniMaterialTypeTag.ConfinedConcrete01, tangent, peak_strain, ultimate_strain, 0.0
    )
    definition.parameters = envelope
    return definition^
