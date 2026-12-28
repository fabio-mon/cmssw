import FWCore.ParameterSet.Config as cms

# Two-hemisphere jets from the transverse thrust axis.
# If applyWeight is true, the per-candidate weights from the ValueMap<float>
# "srcWeights" (keyed on src, e.g. PUPPI weights from puppi/packedpuppi) are
# folded into the scan, the hemisphere assignment and the jet 4-momenta; the
# jet daughters keep pointing to the original candidates.
thrustHemisphereJets = cms.EDProducer(
    "ThrustHemisphereJetProducer",
    src         = cms.InputTag("particleFlow"),
    applyWeight = cms.bool(False),
    srcWeights  = cms.InputTag(""),
    inputEtMin  = cms.double(0.0),
    inputEMin   = cms.double(0.0),
    jetPtMin    = cms.double(0.0),
    nScanSteps  = cms.int32(360),
)
