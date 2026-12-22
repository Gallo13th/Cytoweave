"""Strict SBML L3V2 fixture for the irreversible transfer A -> B."""


def _need(c, m):
    if not c:
        raise ValueError(m)


def write_model(path):
    import libsbml

    d = libsbml.SBMLDocument(3, 2)
    m = d.createModel()
    m.setId("transfer")
    m.setSubstanceUnits("mole")
    m.setTimeUnits("second")
    m.setExtentUnits("mole")
    c = m.createCompartment()
    c.setId("cell")
    c.setSize(1.0)
    c.setUnits("litre")
    c.setSpatialDimensions(3)
    c.setConstant(True)
    for sid, amt in (("A", 2.0), ("B", 0.0)):
        s = m.createSpecies()
        s.setId(sid)
        s.setCompartment("cell")
        s.setInitialAmount(amt)
        s.setSubstanceUnits("mole")
        s.setHasOnlySubstanceUnits(True)
        s.setBoundaryCondition(False)
        s.setConstant(False)
    ud = m.createUnitDefinition()
    ud.setId("per_second")
    u = ud.createUnit()
    u.setKind(libsbml.UNIT_KIND_SECOND)
    u.setExponent(-1)
    u.setScale(0)
    u.setMultiplier(1.0)
    p = m.createParameter()
    p.setId("k")
    p.setValue(0.25)
    p.setUnits("per_second")
    p.setConstant(True)
    r = m.createReaction()
    r.setId("convert")
    r.setReversible(False)
    sr = r.createReactant()
    sr.setSpecies("A")
    sr.setStoichiometry(1.0)
    sp = r.createProduct()
    sp.setSpecies("B")
    sp.setStoichiometry(1.0)
    sr.setConstant(True)
    sp.setConstant(True)
    kl = r.createKineticLaw()
    kl.setMath(libsbml.parseL3Formula("k*A"))
    _need(libsbml.writeSBML(d, str(path)), "write")
    check_model(path)


def check_model(path):
    import libsbml

    d = libsbml.readSBML(str(path))
    for stage in ("read", "consistency"):
        if stage == "consistency":
            d.checkConsistency()
        for i in range(d.getNumErrors()):
            err = d.getError(i)
            if err.getSeverity() >= libsbml.LIBSBML_SEV_ERROR:
                raise ValueError(f"{stage}: {err.getMessage()}")
    _need((d.getLevel(), d.getVersion()) == (3, 2), "version")
    m = d.getModel()
    _need(m is not None, "model")
    _need(m.getId() == "transfer", "id")
    _need(
        m.getSubstanceUnits() == "mole"
        and m.getTimeUnits() == "second"
        and m.getExtentUnits() == "mole",
        "model units",
    )
    _need(m.getConversionFactor() == "", "conversion")
    _need(
        m.getNumRules() == m.getNumEvents() == m.getNumInitialAssignments() == 0,
        "rules/events",
    )
    _need(
        m.getNumFunctionDefinitions() == m.getNumConstraints() == 0,
        "function/constraint",
    )
    _need(
        (
            m.getNumCompartments(),
            m.getNumSpecies(),
            m.getNumParameters(),
            m.getNumReactions(),
            m.getNumUnitDefinitions(),
        )
        == (1, 2, 1, 1, 1),
        "counts",
    )
    c = m.getCompartment(0)
    _need(
        c.getId() == "cell" and c.getSize() == 1.0 and c.getUnits() == "litre",
        "compartment",
    )
    _need(
        c.getSpatialDimensionsAsDouble() == 3 and c.getConstant(), "compartment attrs"
    )
    S = {m.getSpecies(i).getId(): m.getSpecies(i) for i in range(2)}
    _need(set(S) == {"A", "B"}, "species ids")
    for sid, amt in (("A", 2.0), ("B", 0.0)):
        s = S[sid]
        _need(s.getCompartment() == "cell" and s.getSubstanceUnits() == "mole", sid)
        _need(
            not s.isSetConversionFactor()
            and s.getHasOnlySubstanceUnits()
            and not s.getBoundaryCondition()
            and not s.getConstant(),
            sid,
        )
        _need(
            s.isSetInitialAmount()
            and not s.isSetInitialConcentration()
            and s.getInitialAmount() == amt,
            sid,
        )
    p = m.getParameter(0)
    _need(
        p.getId() == "k"
        and p.getValue() == 0.25
        and p.getUnits() == "per_second"
        and p.getConstant(),
        "k",
    )
    ud = m.getUnitDefinition(0)
    _need(ud.getId() == "per_second" and ud.getNumUnits() == 1, "unit def")
    u = ud.getUnit(0)
    _need(
        u.getKind() == libsbml.UNIT_KIND_SECOND
        and u.getExponentAsDouble() == -1
        and u.getScale() == 0
        and u.getMultiplier() == 1.0,
        "unit",
    )
    r = m.getReaction(0)
    _need(
        r.getId() == "convert" and not r.getReversible() and not r.isSetCompartment(),
        "reaction",
    )
    _need(
        r.getNumReactants() == 1
        and r.getNumProducts() == 1
        and r.getNumModifiers() == 0,
        "refs",
    )
    a = r.getReactant(0)
    b = r.getProduct(0)
    _need(
        a.getConstant()
        and b.getConstant()
        and a.getSpecies() == "A"
        and a.getStoichiometry() == 1.0
        and b.getSpecies() == "B"
        and b.getStoichiometry() == 1.0,
        "stoich",
    )
    kl = r.getKineticLaw()
    _need(kl is not None and kl.getNumLocalParameters() == 0, "kinetic")
    ast = kl.getMath()
    _need(
        ast is not None
        and ast.getType() == libsbml.AST_TIMES
        and ast.getNumChildren() == 2,
        "AST",
    )
    x, y = ast.getChild(0), ast.getChild(1)
    _need(
        x.getType() == y.getType() == libsbml.AST_NAME
        and {x.getName(), y.getName()} == {"k", "A"},
        "AST leaves",
    )
    return (
        float(S["A"].getInitialAmount()),
        float(S["B"].getInitialAmount()),
        float(p.getValue()),
    )
