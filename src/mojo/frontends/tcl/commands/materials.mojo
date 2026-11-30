from engine_api.case_builder import CaseBuilder
from ..arguments import Raw, Words, expect, require, word, integer, number, result, optional_number
from engine_api.builder.materials import add_elastic_material, add_elastic_pp_material, add_material


def handle(
    mut s: CaseBuilder, mut in_pattern: Bool, interp: Raw, command: String, n: Int, w: Words
) raises:
    if command == "uniaxialMaterial":
        expect(n >= 3, "uniaxialMaterial expects type and tag")
        var kind = word(w, 1)
        require(kind in ["Elastic", "ElasticPP"], "uniaxial material " + kind)
        var tag = integer(interp, w, 2)
        if kind == "Elastic":
            expect(4 <= n <= 6, "Elastic expects tag E ?eta? ?Eneg?")
            var negative_modulus: Optional[Float64] = None
            if n == 6:
                negative_modulus = number(interp, w, 5)
            add_elastic_material(
                s,
                tag,
                number(interp, w, 3),
                optional_number(interp, w, n, 4, 0.0),
                negative_modulus,
            )
        else:
            expect(5 <= n <= 7, "ElasticPP expects tag E epsyP ?epsyN? ?eps0?")
            var positive = number(interp, w, 4)
            var negative = optional_number(interp, w, n, 5, -positive)
            var offset = optional_number(interp, w, n, 6, 0.0)
            add_elastic_pp_material(s, tag, number(interp, w, 3), positive, negative, offset)
