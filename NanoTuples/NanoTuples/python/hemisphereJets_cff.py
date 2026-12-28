import FWCore.ParameterSet.Config as cms

# Two-hemisphere jets from the transverse thrust axis
# (RecoJets/JetProducers/plugins/ThrustHemisphereJetProducer): the candidates
# are split by the sign of their momentum projection on the transverse thrust
# axis, giving exactly two "hemisphere jets" per event. Offline collection from
# packedPFCandidates with PUPPI weights, scouting collection from
# scoutingPFCandidate. This file holds the hemisphere-specific clustering and
# chain assembly only; the shared tagger / substructure / table building blocks
# live in jetReclusteringCommon_cff.py.
#
# Secondary vertices are associated to a hemisphere jet by their azimuth
# relative to the jet's signed thrust axis: |deltaPhi(sv, axis)| < pi/2, i.e.
# the SV must lie on the same side of the thrust plane. The axis is taken from
# the "axis" ValueMap of the hemisphere jet producer (via the jet's original
# reco object for pat jets).
#
# Entry points:
#   setupHemisphereJets(process)              -> NanoAOD tables ThrustHemiJet (+ scouting)
#   setupHemisphereNtuplizerChains(process)   -> DeepNtuplizer chain

from RecoJets.JetProducers.thrustHemisphereJets_cfi import thrustHemisphereJets

from PhysicsTools.NanoAOD.run3scouting_cff import scoutingPFCandidate

from NanoTuples.NanoTuples.jetReclusteringCommon_cff import (
    MIN_JET_PT,
    _ensurePackedPuppi,
    _selectCandidates,
    _makePatJetWrapper,
    _addOfflineTaggers,
    _addScoutingTaggers,
    _makeJetTable,
    _addSubstructurePackedJets,
    _makePatJetsWithJEC,
    _setupGenJetMatching,
)

# Bookkeeping radius for the hemisphere jets (soft-drop R0, substructure
# distMax, PAT rParam and the default deepntuplizer.jetR of the non-scouting
# chains). The hemispheres themselves have no radius; the value is inherited
# from the XCone/AK15 convention of these chains.
HEMISPHERE_R0 = 2.5

# thrust-axis ExtVars stored alongside the jet tables
_THRUST_EXT = ('thrust', 'thrust', 'transverse thrust T (common to both hemispheres)')
_AXIS_EXT = ('axis', 'thrustAxis', 'azimuth of the signed thrust axis of this hemisphere')


def _addHemisphereClustering(process, src, prefix, apply_weight_map=None):
    '''Add a ThrustHemisphereJetProducer on `src`. If apply_weight_map is given,
       the per-candidate weights from that ValueMap<float> (keyed on src) are
       folded into the scan, the hemisphere assignment and the jet 4-momenta.'''
    mod = thrustHemisphereJets.clone(
        src=src,
        jetPtMin=MIN_JET_PT,
    )
    if apply_weight_map is not None:
        mod.applyWeight = cms.bool(True)
        mod.srcWeights = cms.InputTag(apply_weight_map)
    setattr(process, prefix, mod)
    return prefix


def _thrust_ext_vars(jets_label):
    '''Thrust-axis ExtVars of a ThrustHemisphereJetProducer collection.'''
    return [
        (_THRUST_EXT[0], cms.InputTag(jets_label, _THRUST_EXT[1]), _THRUST_EXT[2]),
        (_AXIS_EXT[0], cms.InputTag(jets_label, _AXIS_EXT[1]), _AXIS_EXT[2]),
    ]


def _addHemisphereJetPair(process, runOnMC):
    '''Add both collections (offline: packedPFCandidates+PUPPI; scouting:
       scoutingPFCandidate) for the thrust-hemisphere clustering, including the
       tagger/regression modules and the NanoAOD tables.'''
    # ---- offline jets: packedPFCandidates + PUPPI ----
    puppi_valmap = _ensurePackedPuppi(process)
    offline_src = _selectCandidates(process, 'packedPFCandidates', 'hemisphereOffline')
    offJets = _addHemisphereClustering(process, offline_src, 'thrustHemisphereJetsOffline',
                                       apply_weight_map=puppi_valmap)
    table_name = 'ThrustHemiJet'
    table_doc = ('two-hemisphere jets from the transverse thrust axis,'
                 ' from packedPFCandidates with PUPPI weights')

    offline_modules = [offJets]
    if offline_src != 'packedPFCandidates':
        offline_modules.insert(0, offline_src)
    mods, ext = _addOfflineTaggers(
        process, 'hemisphereOffline', offJets, pf_candidates='packedPFCandidates',
        puppi_value_map=puppi_valmap, tag_radius=HEMISPHERE_R0,
        jet_axis_map=cms.InputTag(offJets, 'axis'))
    offline_modules += mods
    table = _makeJetTable(offJets, table_name, table_doc, ext,
                          extra_ext_vars=_thrust_ext_vars(offJets))
    table_label = 'thrustHemiJetTable'
    setattr(process, table_label, table)
    offline_tables = [table_label]

    # ---- scouting jets: scoutingPFCandidate ----
    scouting_src = _selectCandidates(process, 'scoutingPFCandidate', 'hemisphereScouting')
    scoJets = _addHemisphereClustering(process, scouting_src, 'thrustHemisphereJetsScouting')
    table_name = 'ScoutingThrustHemiJet'
    table_doc = 'two-hemisphere jets from the transverse thrust axis, from scoutingPFCandidate'

    scouting_modules = [scoJets]
    if scouting_src != 'scoutingPFCandidate':
        scouting_modules.insert(0, scouting_src)
    smods, sext = _addScoutingTaggers(process, 'hemisphereScouting', scoJets,
                                      tag_radius=HEMISPHERE_R0)
    scouting_modules += smods
    stable = _makeJetTable(scoJets, table_name, table_doc, sext,
                           extra_ext_vars=_thrust_ext_vars(scoJets))
    stable_label = 'scoutingThrustHemiJetTable'
    setattr(process, stable_label, stable)
    scouting_tables = [stable_label]

    # ---- tasks attached to the corresponding nano paths ----
    offline_task = cms.Task(*[getattr(process, m) for m in offline_modules + offline_tables])
    setattr(process, 'hemisphereOfflineTask', offline_task)
    scouting_task = cms.Task(scoutingPFCandidate,
                             *[getattr(process, m) for m in scouting_modules + scouting_tables])
    setattr(process, 'hemisphereScoutingTask', scouting_task)

    if hasattr(process, 'nanoAOD_step0') and hasattr(process, 'nanoAOD_step1'):
        process.nanoAOD_step0.associate(offline_task)
        process.nanoAOD_step1.associate(scouting_task)
    elif getattr(process, 'schedule', None) is not None:
        process.schedule.associate(offline_task)
        process.schedule.associate(scouting_task)
    # otherwise (e.g. DeepNtuplizer-style configs) the caller attaches
    # process.hemisphereOfflineTask / process.hemisphereScoutingTask itself
    return process


def setupHemisphereJets(process, runOnMC=True):
    '''Produce the transverse-thrust hemisphere jets from packedPFCandidates
       (offline) and scoutingPFCandidate, apply the AK15 taggers/mass
       regressions, and write them into the NanoAOD.'''
    return _addHemisphereJetPair(process, runOnMC)


def customizeAddHemisphereJets(process):
    '''Produce the thrust-hemisphere jet tables in a NanoAOD `process`, gated
       on the environment like the old produceHemisphereJets modifier block:
       enabled unless NANO_HEMISPHERE_JETS is set to 0/false.'''
    import os
    if os.environ.get('NANO_HEMISPHERE_JETS', '') in ('0', 'false', 'False'):
        return process
    mod = cms.Modifier()
    (getattr(mod, 'setChosen', None) or mod._setChosen)()
    mod.toModify(process, setupHemisphereJets)
    return process


###############################################################################
# DeepNtuplizer support
#
# DeepNtuplizer consumes pat::Jet collections and reads the tagger scores from
# the jets' embedded b-discriminators. The builders below therefore produce
#   reco jets (hemispheres, PUPPI-weighted offline) -> bare pat jets ->
#   AK15-model tag infos -> JetTagCollections -> PATJetUpdater embedding all
# tagger/regression outputs as pat discriminators, plus the GenJet matchers.
# On the scouting side, the modules use the "scoutingHemisphereJetRecluster*"
# labels; ScoutFatJetCompleteFiller selects them via its scoutingJetType
# identifier "scoutingHemisphereJet".
###############################################################################

def _setupHemisphereOfflineNtuplizerChain(process, jetR, runOnMC=True):
    '''Offline chain for DeepNtuplizer. Returns (jets_label, discriminators,
       module_labels, axis_map): axis_map is the "axis" ValueMap of the
       hemisphere jet producer, to be assigned to deepntuplizer.jetAxisMap so
       that the SV fillers associate SVs by |deltaPhi(sv, axis)| < pi/2.'''
    puppi_valmap = _ensurePackedPuppi(process)
    src = _selectCandidates(process, 'packedPFCandidates', 'hemisphereOffline')
    jets = _addHemisphereClustering(process, src, 'thrustHemisphereJetsOffline',
                                    apply_weight_map=puppi_valmap)
    axis_map = cms.InputTag(jets, 'axis')
    # pat jets with JEC factors (DeepNtuplizer's JetHelper reads correctedP4),
    # then attach the soft-drop subjets
    pat_label = _makePatJetsWithJEC(process, 'hemisphereOffline', jets, HEMISPHERE_R0,
                                    runOnMC=runOnMC)
    merged_label, sd_modules = _addSubstructurePackedJets(process, 'hemisphereNt', HEMISPHERE_R0,
                                                          src, weights_valmap=puppi_valmap)
    jets_packed = 'hemisphereOfflinePatJetsWithSubjets'
    setattr(process, jets_packed, cms.EDProducer(
        'JetSubstructurePacker',
        jetSrc=cms.InputTag(pat_label),
        distMax=cms.double(float(HEMISPHERE_R0)),
        fixDaughters=cms.bool(False),
        algoTags=cms.VInputTag(cms.InputTag(merged_label)),
        algoLabels=cms.vstring('SoftDrop'),
    ))
    mods, discriminators = _addOfflineTaggers(
        process, 'hemisphereOfflineNt', jets, pf_candidates='packedPFCandidates',
        puppi_value_map=puppi_valmap, tagjets_label=jets_packed, produce_value_map=False,
        tag_radius=jetR, jet_axis_map=axis_map)

    # DeepNtuplizer's FatJetInfoFiller reads the substructure observables as
    # pat-jet userFloats with fixed names derived from jetR:
    #   NjettinessAK<10*jetR>Puppi:tau1/2/3 and AK<10*jetR>PFJetsPuppiSoftDropMass
    jetTag = 'AK%d' % int(round(10 * jetR))
    nj_label = f'Njettiness{jetTag}Puppi'
    from RecoJets.JetProducers.nJettinessAdder_cfi import Njettiness
    setattr(process, nj_label, Njettiness.clone(
        src=jets_packed, Njets=cms.vuint32(1, 2, 3), R0=cms.double(jetR),
        srcWeights='packedpuppi',
    ))
    sdmass_label = f'{jetTag.lower()}PFJetsPuppiSoftDropMass'
    setattr(process, sdmass_label, cms.EDProducer(
        'RecoJetDeltaRValueMapProducer',
        src=cms.InputTag(jets_packed),
        matched=cms.InputTag('hemisphereNtSoftDrop'),
        distMax=cms.double(float(HEMISPHERE_R0)),
        value=cms.string('mass'),
    ))
    fillerFloats = [cms.InputTag(nj_label, f'tau{n}') for n in (1, 2, 3)] + [cms.InputTag(sdmass_label)]

    from PhysicsTools.PatAlgos.producersLayer1.jetUpdater_cfi import updatedPatJets
    jets_out = 'hemisphereOfflinePatJetsTagged'
    setattr(process, jets_out, updatedPatJets.clone(
        jetSource=cms.InputTag(jets_packed),
        addJetCorrFactors=cms.bool(False),
        addBTagInfo=cms.bool(True),
        addDiscriminators=cms.bool(True),
        discriminatorSources=[cms.InputTag(d) for d in discriminators],
        addTagInfos=cms.bool(False),
        userData=cms.PSet(
            userFloats=cms.PSet(src=cms.VInputTag(*fillerFloats)),
            userInts=cms.PSet(src=cms.VInputTag()),
            userClasses=cms.PSet(src=cms.VInputTag('')),
            userCands=cms.PSet(src=cms.VInputTag('')),
        ),
    ))

    modules = [jets, pat_label, jets_packed, *sd_modules, nj_label, sdmass_label, *mods, jets_out]
    if src != 'packedPFCandidates':
        modules.insert(0, src)
    return jets_out, discriminators, modules, axis_map


def _setupHemisphereScoutingNtuplizerChain(process, jetR):
    '''Scouting chain for DeepNtuplizer ScoutFatJetCompleteFiller: thrust-
       hemisphere jets from scoutingPFCandidate plus the scouting AK15 taggers,
       substructure and soft-drop modules, all named with the
       scoutingHemisphereJetRecluster* labels the filler selects via
       scoutingJetType="scoutingHemisphereJet". Returns
       (jets_label, module_labels).'''
    if not hasattr(process, 'scoutingPFCandidate'):
        process.scoutingPFCandidate = scoutingPFCandidate.clone()

    src = _selectCandidates(process, 'scoutingPFCandidate', 'hemisphereScouting')
    jets = 'scoutingHemisphereJetRecluster'   # label family for scoutingJetType="scoutingHemisphereJet"
    process.scoutingHemisphereJetRecluster = thrustHemisphereJets.clone(
        src=src, jetPtMin=MIN_JET_PT)

    # substructure + soft-drop (as in the scouting AK15 chain)
    from RecoJets.JetProducers.nJettinessAdder_cfi import Njettiness
    from RecoJets.JetProducers.ECF_cff import ecfNbeta1
    from RecoJets.JetProducers.ak4PFJets_cfi import ak4PFJets
    process.scoutingHemisphereJetReclusterNjettiness = Njettiness.clone(
        src=jets, srcWeights='')
    process.scoutingHemisphereJetReclusterEcfNbeta1 = ecfNbeta1.clone(
        src=jets, srcWeights='')
    process.scoutingHemisphereJetReclusterSoftDrop = ak4PFJets.clone(
        src=src,
        rParam=cms.double(HEMISPHERE_R0), jetPtMin=cms.double(MIN_JET_PT),
        useSoftDrop=cms.bool(True), zcut=cms.double(0.1), beta=cms.double(0.0),
        R0=cms.double(HEMISPHERE_R0), useExplicitGhosts=cms.bool(True),
        writeCompound=cms.bool(True), jetCollInstanceName=cms.string('SubJets'),
    )
    process.scoutingHemisphereJetReclusterSoftDropMass = cms.EDProducer(
        'RecoJetDeltaRValueMapProducer',
        src=cms.InputTag(jets),
        matched=cms.InputTag('scoutingHemisphereJetReclusterSoftDrop'),
        distMax=cms.double(HEMISPHERE_R0), value=cms.string('mass'),
    )
    tagger_mods, _ = _addScoutingTaggers(process, 'scoutingHemisphereJetRecluster', jets,
                                         tag_radius=jetR)

    modules = ['scoutingPFCandidate', jets,
               'scoutingHemisphereJetReclusterNjettiness', 'scoutingHemisphereJetReclusterEcfNbeta1',
               'scoutingHemisphereJetReclusterSoftDrop', 'scoutingHemisphereJetReclusterSoftDropMass',
               *tagger_mods]
    if src != 'scoutingPFCandidate':
        modules.insert(1, src)
    return jets, modules


def setupHemisphereNtuplizerChains(process, withScouting=True, runOnMC=True, jetR=None):
    '''Prepare everything DeepNtuplizer needs for thrust-hemisphere jets.
       Returns a dict with:
         jets            : pat jets with the AK15-model discriminators embedded
         discriminators  : list of "module:flavour" strings embedded
         genMatches      : the four GenJetMatcher value-map labels
         scoutMatch      : offline <-> scouting JetMatcherDRAllowEmpty label
                           (None if withScouting=False)
         axisMap         : "axis" ValueMap of the hemisphere jet producer;
                           assign to deepntuplizer.jetAxisMap to associate the
                           secondary vertices by |deltaPhi(sv, axis)| < pi/2
         moduleLabels    : module labels to put on the ntuplizer path's task
       jetR is the value to assign to deepntuplizer.jetR; it determines the
       userFloat names the fillers read (NjettinessAK<10*jetR>Puppi:tau* etc.)
       and must be 1.5 when withScouting=True (ScoutFatJetCompleteFiller's
       AK15 branch). Nothing is scheduled here.'''
    if jetR is None:
        jetR = float(HEMISPHERE_R0)
    jets, discriminators, modules, axis_map = _setupHemisphereOfflineNtuplizerChain(
        process, jetR, runOnMC=runOnMC)
    gen_matches, gen_modules = [], []
    if runOnMC:
        gen_matches, gen_modules = _setupGenJetMatching(process, jets, 'hemisphereGenJets', jetR,
                                                        runOnMC=runOnMC)

    scout_match = None
    scout_modules = []
    if withScouting:
        scout_jets, scout_modules = _setupHemisphereScoutingNtuplizerChain(process, jetR)
        scout_match = 'hemisphereScoutMatch'
        setattr(process, scout_match, cms.EDProducer(
            'JetMatcherDRAllowEmpty',
            source=cms.InputTag(jets),
            matched=cms.InputTag(scout_jets),
        ))
        scout_modules.append(scout_match)

    return dict(jets=jets, discriminators=discriminators, genMatches=gen_matches,
                scoutMatch=scout_match, axisMap=axis_map,
                moduleLabels=modules + gen_modules + scout_modules)
