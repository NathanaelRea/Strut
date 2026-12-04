from elements.joint2d_damage import Joint2DDamage, Joint2DDamageDef


def snap_damage_models() -> List[String]:
    return ["NormalizedPeak", "ParkAng", "HystereticEnergy", "Mehanny", "Kratzig"]


def snap_damage_measures() -> List[String]:
    return ["", "force", "deformation", "plastic", "energy"]


def snap_properties(
    values: List[Float64], damage: List[Optional[Joint2DDamageDef]]
) -> List[Float64]:
    var encoded = values.copy()
    var models = snap_damage_models()
    var measures = snap_damage_measures()
    for item in damage:
        var model = 0
        var measure = 0
        var count = 0
        if item:
            ref definition = item.value()
            for i in range(len(models)):
                if definition.model == models[i]:
                    model = i + 1
                    break
            for i in range(len(measures)):
                if definition.measure == measures[i]:
                    measure = i
                    break
            count = len(definition.parameters)
        encoded.extend([Float64(model), Float64(measure), Float64(count)])
        if item:
            encoded.extend(item.value().parameters.copy())
    return encoded^


def _damage_definitions(properties: List[Float64], start: Int, count: Int) -> List[Joint2DDamage]:
    var models = snap_damage_models()
    var measures = snap_damage_measures()
    var states: List[Joint2DDamage] = []
    var index = start
    for _ in range(count):
        var model = Int(properties[index])
        var measure = Int(properties[index + 1])
        var parameter_count = Int(properties[index + 2])
        index += 3
        if model == 0:
            states.append(Joint2DDamage())
        else:
            var values: List[Float64] = []
            for j in range(parameter_count):
                values.append(properties[index + j])
            states.append(
                Joint2DDamage(Joint2DDamageDef(models[model - 1], measures[measure], values^))
            )
        index += parameter_count
    return states^


struct SnapDamageHistory(Copyable, Movable):
    var trial: List[Joint2DDamage]
    var committed: List[Joint2DDamage]
    var previous: List[Joint2DDamage]

    def __init__(out self, properties: List[Float64], start: Int, count: Int):
        self.trial = _damage_definitions(properties, start, count)
        self.committed = self.trial.copy()
        self.previous = self.trial.copy()

    def has(self, index: Int) -> Bool:
        return Bool(self.trial[index].definition)

    def response(mut self, index: Int, direction: Int = 0) -> Float64:
        ref trial = self.trial[index]
        if not trial.definition:
            return 0.0
        ref committed = self.committed[index]
        if trial.definition.value().model == "HystereticEnergy":
            var cyclic = committed.cycle_damage
            var excursion = trial.excursion_damage
            trial.damage_value = cyclic + excursion - excursion * cyclic
            if trial.damage_value < committed.damage_value:
                trial.damage_value = committed.damage_value
            return trial.damage_value
        return trial.directional_damage(direction)

    def commit(mut self, index: Int, strain: Float64, stress: Float64, stiffness: Float64):
        ref trial = self.trial[index]
        if not trial.definition:
            return
        self.previous[index] = self.committed[index].copy()
        var damage = self.committed[index].copy()
        # HystereticEnergy::setTrial leaves the cached scalar in the trial record.
        if damage.definition.value().model == "HystereticEnergy":
            damage.damage_value = trial.damage_value
        damage.commit(strain, stress, stiffness)
        trial = damage.copy()
        self.committed[index] = damage^

    def revert(mut self):
        self.committed = self.previous.copy()
