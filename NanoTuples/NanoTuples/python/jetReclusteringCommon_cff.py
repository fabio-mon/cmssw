import FWCore.ParameterSet.Config as cms
from PhysicsTools.NanoAOD.common_cff import P4Vars, Var, ExtVar

# Shared building blocks for the reclustered-fatjet chains:
#   * xconeJets_cff.py       : exclusive XCone jets (N=2, R0=2.5, beta=2)
#   * hemisphereJets_cff.py  : two-hemisphere jets from the transverse thrust axis
#
# Everything in here is algorithm-agnostic: the callers pass the jet
# collections, module-name prefixes and radii. The algorithm-specific
# clustering and chain assembly live in the two files above. For each jet
# clustering two collections are produced, depending on the input PF
# candidates:
#   * "normal"  : packedPFCandidates with PUPPI weights from the "packedpuppi"
#                 value map (via applyWeight/srcWeights on the jet producers)
#   * "scouting": scoutingPFCandidate (unweighted)
#
# Until taggers/regressions optimised for these jets are available, the
# taggers and mass regressions developed for AK15 jets are applied:
#   * offline : ParticleNet-MD ak15 V02d, ParticleNet mass regression ak15 V01c,
#               OfflineGlobalParticleTransformerAK15 (ParTv3)  -> same models as
#               used for the AK15 chain in NanoTuples/NanoTuples/python/ak15_cff.py
#   * scouting: Run3Scouting ParticleNetAK8 (+ mass regression) and the HLT
#               GlobalParticleTransformerAK15 model -> same as the scouting AK15
#               chain in PhysicsTools/NanoAOD/python/run3scouting_cff.py

from RecoBTag.ONNXRuntime.pfParticleNet_cff import (
    pfParticleNetTagInfos,
    pfMassDecorrelatedParticleNetJetTags,
    pfParticleNetMassRegressionJetTags,
    _pfMassDecorrelatedParticleNetJetTagsProbs,
    _pfParticleNetMassRegressionOutputs,
)
from RecoBTag.ONNXRuntime.pfParticleTransformerAK15_cff import (
    pfParticleTransformerAK15TagInfos,
    pfParticleTransformerAK15JetTags,
)

from PhysicsTools.NanoAOD.run3scouting_cff import (
    scoutingPFCandidate,
    scoutingFatPFJet15ReclusterParticleNetJetTagInfos,
    scoutingFatPFJet15ReclusterParticleNetJetTags,
    scoutingFatPFJet15ReclusterParticleNetMassRegressionJetTags,
    scoutingFatPFJet15ReclusterGlobalParticleTransformerJetTagInfos,
    scoutingFatPFJet15ReclusterGlobalParticleTransformerJetTags,
    scoutingFatPFJet15ReclusterTable,
)

# minimum jet pt for jet finding and for filling the tag info
MIN_JET_PT = 20.0

# tagger / regression models developed for AK15 jets
_offline_models = dict(
    pn_md_json='RecoBTag/Combined/data/ParticleNet-MD/ak15/V02d/preprocess.json',
    pn_md_model='RecoBTag/Combined/data/ParticleNet-MD/ak15/V02d/particle-net.onnx',
    pn_reg_json='RecoBTag/Combined/data/MassRegression/ak15/V01c/preprocess.json',
    pn_reg_model='RecoBTag/Combined/data/MassRegression/ak15/V01c/particle_net_regression.onnx',
    part_json='RecoBTag/Combined/data/OfflineGlobalParticleTransformerAK15/preprocess.json',
    part_model='RecoBTag/Combined/data/OfflineGlobalParticleTransformerAK15/model_ak15.onnx',
)

# output flavour names of the offline AK15 taggers
_pnmd_flavs = [d.split(':')[1] for d in _pfMassDecorrelatedParticleNetJetTagsProbs]
_pnreg_flavs = [d.split(':')[1] for d in _pfParticleNetMassRegressionOutputs]
_part_flavs = list(pfParticleTransformerAK15JetTags.flav_names)


def _scout_pn_branch(flav):
    # probQCDall -> particleNet_prob_QCD ; probHbb -> particleNet_prob_Hbb
    return 'particleNet_prob_QCD' if flav == 'probQCDall' else 'particleNet_prob_' + flav[4:]


def _scout_part_branch(flav):
    # probXbb -> scoutGlobalParT_probXbb ; massCorrGeneric -> scoutGlobalParT_massCorrGeneric
    return 'scoutGlobalParT_' + flav


def _ensurePackedPuppi(process):
    '''Make sure the "packedpuppi" weight value map (keyed on packedPFCandidates) exists.
       Returns the value map label.'''
    if not hasattr(process, 'packedpuppi'):
        from PhysicsTools.PatAlgos.tools.helpers import getPatAlgosToolsTask, addToProcessAndTask
        from CommonTools.PileupAlgos.Puppi_cff import puppi
        addToProcessAndTask('packedpuppi', puppi.clone(
            useExistingWeights=True,
            candName='packedPFCandidates',
            vertexName='offlineSlimmedPrimaryVertices'), process, getPatAlgosToolsTask(process))
    return 'packedpuppi'


###############################################################################
# jet clustering helpers
###############################################################################

def _selectCandidates(process, src, prefix, ptMin=None, maxAbsEta=None):
    '''Optionally select the input PF candidates by pt and |eta| with a
       CandPtrSelector (keeps edm::Ptr references, so jet daughters and PUPPI
       weight lookups stay keyed to the original collection). Returns the input
       collection label to use. With no cuts (default) the input label is
       returned unchanged and no extra module is created.'''
    cuts = []
    if ptMin and ptMin > 0:
        cuts.append(f'pt() > {ptMin}')
    if maxAbsEta is not None:
        cuts.append(f'abs(eta()) < {maxAbsEta}')
    if not cuts:
        return src
    label = prefix + 'Cands'
    setattr(process, label, cms.EDFilter(
        'CandPtrSelector',
        src=cms.InputTag(src),
        cut=cms.string(' && '.join(cuts)),
    ))
    return label


def _makePatJetWrapper(process, prefix, jets_label):
    '''Bare pat::Jet wrapper for a reco jet collection (no JEC/b-tag/gen info),
       needed because GlobalParticleTransformerAK8TagInfoProducer requires
       pat::Jet input. The pat jets keep the original jet order and their
       daughter pointers still reference the original candidates.'''
    from PhysicsTools.PatAlgos.producersLayer1.jetProducer_cfi import patJets
    pat_label = prefix + 'PatJets'
    setattr(process, pat_label, patJets.clone(
        jetSource=cms.InputTag(jets_label),
        addJetCorrFactors=cms.bool(False),
        addBTagInfo=cms.bool(False),
        addTagInfos=cms.bool(False),
        addAssociatedTracks=cms.bool(False),
        addJetCharge=cms.bool(False),
        addJetID=cms.bool(False),
        addGenPartonMatch=cms.bool(False),
        addGenJetMatch=cms.bool(False),
        addPartonJetMatch=cms.bool(False),
        addJetFlavourInfo=cms.bool(False),
        getJetMCFlavour=cms.bool(False),
        addEfficiencies=cms.bool(False),
        addResolutions=cms.bool(False),
    ))
    return pat_label


###############################################################################
# taggers and regression
###############################################################################

def _addOfflineTaggers(process, prefix, jets_label, pf_candidates, puppi_value_map,
                       tag_radius, tagjets_label=None, produce_value_map=True,
                       jet_axis_map=None):
    '''Apply the offline AK15 taggers and mass regression to a jet collection.

       tagjets_label can redirect the tag-info/tagger input jets (e.g. to a
       pat::Jet version of the same jets, needed by the GlobalParT tag infos);
       if given, no internal pat-jet wrapper is created -- it is the caller's
       job to provide it (this is the DeepNtuplizer mode).

       With produce_value_map=True (default, for NanoAOD tables) the ONNX
       producers make value maps keyed on the original reco jets and the
       returned list contains (branch, InputTag, doc) ExtVars for the tables.
       With False (DeepNtuplizer mode) they produce JetTagCollections keyed on
       tagjets (pat jets) and the returned list contains the discriminator
       strings "module:flavour" suitable for PATJetUpdater.addDiscriminators.

       jet_axis_map: optional ValueMap<float> with the signed thrust-axis
       azimuth per jet (keyed on the original reco jets). When set (thrust-
       hemisphere jets), the tag infos associate secondary vertices to a jet by
       |deltaPhi(sv, axis)| < pi/2 instead of the deltaR < tag_radius cone.
    '''
    ti_jets = tagjets_label or jets_label
    tag_radius = float(tag_radius)
    if jet_axis_map is None:
        jet_axis_map = cms.InputTag('')
    # ParticleNet tag infos (DeepBoostedJetTagInfoProducer, offline features)
    pn_taginfos_label = prefix + 'ParticleNetTagInfos'
    setattr(process, pn_taginfos_label, pfParticleNetTagInfos.clone(
        jets=cms.InputTag(ti_jets),
        jet_radius=tag_radius,
        min_jet_pt=MIN_JET_PT,
        vertices=cms.InputTag('offlineSlimmedPrimaryVertices'),
        secondary_vertices=cms.InputTag('slimmedSecondaryVertices'),
        pf_candidates=cms.InputTag(pf_candidates),
        puppi_value_map=cms.InputTag(puppi_value_map),
        vertex_associator=cms.InputTag(''),
        jet_axis_map=jet_axis_map,
    ))
    # ParticleNet-MD (ak15 V02d model)
    pn_tags_label = prefix + 'ParticleNetTags'
    setattr(process, pn_tags_label, pfMassDecorrelatedParticleNetJetTags.clone(
        jets=cms.InputTag(ti_jets),
        src=cms.InputTag(pn_taginfos_label),
        preprocess_json=_offline_models['pn_md_json'],
        model_path=_offline_models['pn_md_model'],
        produceValueMap=cms.untracked.bool(produce_value_map),
    ))
    # ParticleNet mass regression (ak15 V01c model); reuses the same tag infos
    reg_label = prefix + 'ParticleNetMassRegressionTags'
    setattr(process, reg_label, pfParticleNetMassRegressionJetTags.clone(
        jets=cms.InputTag(ti_jets),
        src=cms.InputTag(pn_taginfos_label),
        preprocess_json=_offline_models['pn_reg_json'],
        model_path=_offline_models['pn_reg_model'],
        produceValueMap=cms.untracked.bool(produce_value_map),
    ))
    # GlobalParticleTransformer (OfflineGlobalParticleTransformerAK15, ParTv3)
    # needs pat::Jet input; if the caller did not provide one, wrap the reco
    # jets first; in value-map mode the tagger fills its value maps from the
    # reco jets (same order) so the flat table can use them.
    if tagjets_label is None:
        part_pat_label = _makePatJetWrapper(process, prefix, jets_label)
    else:
        part_pat_label = tagjets_label
    part_taginfos_label = prefix + 'ParticleTransformerTagInfos'
    setattr(process, part_taginfos_label, pfParticleTransformerAK15TagInfos.clone(
        jets=cms.InputTag(part_pat_label),
        jet_radius=tag_radius,
        min_jet_pt=MIN_JET_PT,
        vertices=cms.InputTag('offlineSlimmedPrimaryVertices'),
        secondary_vertices=cms.InputTag('slimmedSecondaryVertices'),
        lost_tracks=cms.InputTag('lostTracks'),
        pf_candidates=cms.InputTag(pf_candidates),
        puppi_value_map=cms.InputTag(puppi_value_map),
        vertex_associator=cms.InputTag(''),
        jet_axis_map=jet_axis_map,
    ))
    part_label = prefix + 'ParticleTransformerTags'
    setattr(process, part_label, pfParticleTransformerAK15JetTags.clone(
        jets=cms.InputTag(jets_label if tagjets_label is None else ti_jets),
        src=cms.InputTag(part_taginfos_label),
        preprocess_json=_offline_models['part_json'],
        model_path=_offline_models['part_model'],
        produceValueMap=cms.untracked.bool(produce_value_map),
    ))

    modules = [pn_taginfos_label, pn_tags_label, reg_label, part_taginfos_label, part_label]
    if tagjets_label is None:
        modules.append(part_pat_label)

    outputs = []
    for flavs, mod, branch_prefix, model in [(_pnmd_flavs, pn_tags_label, 'ParticleNetMD_', 'ParticleNet-MD (ak15 V02d)'),
                                              (_pnreg_flavs, reg_label, 'ParticleNetMD_', 'ParticleNet mass regression (ak15 V01c)'),
                                              (_part_flavs, part_label, 'ParTv3_', 'Offline GlobalParT (AK15 model)')]:
        for flav in flavs:
            if produce_value_map:
                outputs.append((branch_prefix + flav,
                                cms.InputTag(mod, flav),
                                model + ' ' + flav))
            else:
                outputs.append(mod + ':' + flav)
    return modules, outputs


def _addScoutingTaggers(process, prefix, jets_label, tag_radius):
    '''Apply the scouting AK15 taggers and mass regression to a jet collection
       reclustered from scoutingPFCandidate. tag_radius sets the tag infos'
       jet_radius (use deepntuplizer.jetR when called from the ntuplizer
       chain, to keep the tagger's SV window in sync with the ntuple content).'''
    tag_radius = float(tag_radius)
    pn_taginfos_label = prefix + 'ParticleNetJetTagInfos'
    setattr(process, pn_taginfos_label, scoutingFatPFJet15ReclusterParticleNetJetTagInfos.clone(
        jets=cms.InputTag(jets_label),
        jet_radius=tag_radius,
        min_jet_pt=MIN_JET_PT,
    ))
    pn_tags_label = prefix + 'ParticleNetJetTags'
    setattr(process, pn_tags_label, scoutingFatPFJet15ReclusterParticleNetJetTags.clone(
        jets=cms.InputTag(jets_label),
        src=cms.InputTag(pn_taginfos_label),
    ))
    reg_label = prefix + 'ParticleNetMassRegressionJetTags'
    setattr(process, reg_label, scoutingFatPFJet15ReclusterParticleNetMassRegressionJetTags.clone(
        jets=cms.InputTag(jets_label),
        src=cms.InputTag(pn_taginfos_label),
    ))
    part_taginfos_label = prefix + 'GlobalParticleTransformerJetTagInfos'
    setattr(process, part_taginfos_label, scoutingFatPFJet15ReclusterGlobalParticleTransformerJetTagInfos.clone(
        jets=cms.InputTag(jets_label),
        jet_radius=tag_radius,
        min_jet_pt=MIN_JET_PT,
    ))
    part_label = prefix + 'GlobalParticleTransformerJetTags'
    setattr(process, part_label, scoutingFatPFJet15ReclusterGlobalParticleTransformerJetTags.clone(
        jets=cms.InputTag(jets_label),
        src=cms.InputTag(part_taginfos_label),
    ))

    ext_vars = []
    for flav in scoutingFatPFJet15ReclusterParticleNetJetTags.flav_names:
        ext_vars.append((_scout_pn_branch(flav),
                         cms.InputTag(pn_tags_label, flav),
                         'Scouting ParticleNet (AK15 model) ' + flav))
    for flav in scoutingFatPFJet15ReclusterParticleNetMassRegressionJetTags.flav_names:
        ext_vars.append(('particleNet_' + flav,
                         cms.InputTag(reg_label, flav),
                         'Scouting ParticleNet (AK15 model) regressed ' + flav))
    for flav in scoutingFatPFJet15ReclusterGlobalParticleTransformerJetTags.flav_names:
        ext_vars.append((_scout_part_branch(flav),
                         cms.InputTag(part_label, flav),
                         'Scouting GlobalParT (HLT AK15 model) ' + flav))
    return [pn_taginfos_label, pn_tags_label, reg_label, part_taginfos_label, part_label], ext_vars


###############################################################################
# flat tables
###############################################################################

def _makeJetTable(jets_label, name, doc, ext_vars, extra_ext_vars=None):
    '''Flat table for a reco::PFJet collection with tagger ExtVars.
       extra_ext_vars: optional list of (branch, InputTag, doc) triples, e.g.
       the thrust-axis information of the hemisphere jets.'''
    table = scoutingFatPFJet15ReclusterTable.clone(
        src=cms.InputTag(jets_label),
        name=cms.string(name),
        doc=cms.string(doc),
    )
    extvars = cms.PSet()
    for branch, src, vardoc in ext_vars:
        setattr(extvars, branch, ExtVar(src, float, doc=vardoc, precision=10))
    for branch, src, vardoc in (extra_ext_vars or []):
        setattr(extvars, branch, ExtVar(src, float, doc=vardoc, precision=10))
    table.externalVariables = extvars
    return table


###############################################################################
# substructure and PAT machinery (DeepNtuplizer chains)
###############################################################################

def _addSubstructurePackedJets(process, prefix, r0, cand_src, weights_valmap=None):
    '''DeepNtuplizer requires every jet to carry a subjet collection
       (JetHelper throws otherwise). Produce soft-drop jets from the same
       candidates, attach their subjets to the pat jets via BoostedJetMerger +
       JetSubstructurePacker (same modules as the AK15 chain), and return the
       label of the packed pat jets.'''
    from RecoJets.JetProducers.ak4PFJets_cfi import ak4PFJets
    from PhysicsTools.PatAlgos.producersLayer1.jetProducer_cfi import patJets

    r0 = float(r0)

    sd = prefix + 'SoftDrop'
    sd_mod = ak4PFJets.clone(
        src=cand_src, rParam=cms.double(r0), jetPtMin=cms.double(MIN_JET_PT),
        useSoftDrop=cms.bool(True), zcut=cms.double(0.1), beta=cms.double(0.0),
        R0=cms.double(r0), useExplicitGhosts=cms.bool(True),
        writeCompound=cms.bool(True), jetCollInstanceName=cms.string('SubJets'),
    )
    if weights_valmap:
        sd_mod.applyWeight = cms.bool(True)
        sd_mod.srcWeights = cms.InputTag(weights_valmap)
    setattr(process, sd, sd_mod)

    import PhysicsTools.PatAlgos.tools.jetTools as jetTools

    def _pat_it(labelName, jetSource, payload='AK8PFPuppi'):
        jetTools.addJetCollection(
            process,
            labelName=labelName,
            jetSource=cms.InputTag(jetSource),
            jetCorrections=(payload, cms.vstring(['L2Relative', 'L3Absolute', 'L2L3Residual']), 'None'),
            pfCandidates=cms.InputTag('packedPFCandidates'),
            pvSource=cms.InputTag('offlineSlimmedPrimaryVertices'),
            svSource=cms.InputTag('slimmedSecondaryVertices'),
            muSource=cms.InputTag('slimmedMuons'),
            elSource=cms.InputTag('slimmedElectrons'),
            genParticles=cms.InputTag('prunedGenParticles'),
            genJetCollection=cms.InputTag('slimmedGenJets'),
            btagDiscriminators=['None'],
            getJetMCFlavour=False,
            rParam=r0,
        )
        return 'patJets' + labelName[:1].upper() + labelName[1:]

    sd_pat = _pat_it(prefix + 'SoftDrop', sd)
    sub_pat = _pat_it(prefix + 'SoftDropSubjets', cms.InputTag(sd, 'SubJets').value(),
                      payload='AK4PFPuppi')

    merged_label = prefix + 'SoftDropPacked'
    setattr(process, merged_label, cms.EDProducer(
        'BoostedJetMerger',
        jetSrc=cms.InputTag(sd_pat),
        subjetSrc=cms.InputTag(sub_pat),
    ))

    return merged_label, [sd, sd_pat, sub_pat, merged_label]


def _makePatJetsWithJEC(process, label, jets_label, r0, runOnMC=True):
    '''Full pat jets with AK8PFPuppi JEC factors (needed by DeepNtuplizer's
       JetHelper, which reads jet.correctedP4). Returns the pat jets label.'''
    from PhysicsTools.PatAlgos.tools.jetTools import addJetCollection
    labelName = f'{label}'
    addJetCollection(
        process,
        labelName=labelName,
        jetSource=cms.InputTag(jets_label),
        jetCorrections=('AK8PFPuppi', cms.vstring(['L2Relative', 'L3Absolute', 'L2L3Residual']), 'None'),
        pfCandidates=cms.InputTag('packedPFCandidates'),
        pvSource=cms.InputTag('offlineSlimmedPrimaryVertices'),
        svSource=cms.InputTag('slimmedSecondaryVertices'),
        muSource=cms.InputTag('slimmedMuons'),
        elSource=cms.InputTag('slimmedElectrons'),
        genParticles=cms.InputTag('prunedGenParticles'),
        genJetCollection=cms.InputTag('slimmedGenJets'),
        btagDiscriminators=['None'],
        getJetMCFlavour=False,
        rParam=float(r0),
    )
    return 'patJets' + labelName[:1].upper() + labelName[1:]


def _setupGenJetMatching(process, jets_label, base, jetR, runOnMC=True):
    '''Anti-kT GenJets (with/without neutrinos, plus soft-drop) and the four
       GenJetMatcher value maps expected by DeepNtuplizer. `base` is the module
       name prefix (e.g. 'xconeGenJets'). Returns (match_labels, module_labels).'''
    from RecoJets.JetProducers.ak8GenJets_cfi import ak8GenJets
    from RecoJets.Configuration.GenJetParticles_cff import genParticlesForJetsNoNu

    setattr(process, f'{base}WithNu', ak8GenJets.clone(
        src='packedGenParticles', rParam=cms.double(jetR), jetPtMin=100.0))
    setattr(process, f'{base}WithNuSoftDrop', getattr(process, f'{base}WithNu').clone(
        useSoftDrop=cms.bool(True), zcut=cms.double(0.1), beta=cms.double(0.0),
        R0=cms.double(jetR), useExplicitGhosts=cms.bool(True)))
    setattr(process, 'packedGenParticlesForJetsNoNu',
            genParticlesForJetsNoNu.clone(src='packedGenParticles'))
    setattr(process, f'{base}NoNu', getattr(process, f'{base}WithNu').clone(
        src='packedGenParticlesForJetsNoNu'))
    setattr(process, f'{base}NoNuSoftDrop', getattr(process, f'{base}WithNuSoftDrop').clone(
        src='packedGenParticlesForJetsNoNu'))

    def _matcher(name, matched):
        setattr(process, name, cms.EDProducer(
            'GenJetMatcher',
            src=cms.InputTag(jets_label),
            matched=cms.InputTag(matched),
            mcPdgId=cms.vint32(), mcStatus=cms.vint32(), checkCharge=cms.bool(False),
            maxDeltaR=cms.double(jetR),
            resolveAmbiguities=cms.bool(True),
            resolveByMatchQuality=cms.bool(False),
        ))
        return name

    matches = [
        _matcher(f'{base}WithNuMatch', f'{base}WithNu'),
        _matcher(f'{base}WithNuSoftDropMatch', f'{base}WithNuSoftDrop'),
        _matcher(f'{base}NoNuMatch', f'{base}NoNu'),
        _matcher(f'{base}NoNuSoftDropMatch', f'{base}NoNuSoftDrop'),
    ]
    modules = [f'{base}WithNu', f'{base}WithNuSoftDrop', 'packedGenParticlesForJetsNoNu',
               f'{base}NoNu', f'{base}NoNuSoftDrop', *matches]
    return matches, modules
