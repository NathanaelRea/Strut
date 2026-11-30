def insert_soil_definition[
    T: Copyable & Deinitable
](mut definitions: List[T], var definition: T, index: Int):
    definitions.append(definition^)
    var i = len(definitions) - 1
    while i > index:
        var previous = definitions[i - 1].copy()
        definitions[i - 1] = definitions[i].copy()
        definitions[i] = previous^
        i -= 1
