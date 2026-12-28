// ThrustHemisphereJetProducer
// ---------------------------
// Partitions an event into two hemispheres using the *transverse* thrust axis,
// and produces the two "hemisphere jets" (sum of the four-momenta of the
// candidates assigned to each side). Direct CMSSW port of:
//
//   /eos/home-f/fmonti/AgentTest/thrust_hemispheres_reco.py
//
// Algorithm:
//   the transverse thrust axis direction phi_T in [0, pi) is found by scanning
//   'nScanSteps' directions and maximizing
//
//      T = sum_i | p_i^T . n | / sum_i pT_i ,   n = (cos phi_T, sin phi_T)
//
//   each input candidate is assigned to hemisphere +/- according to the sign
//   of its transverse-momentum projection onto n.
//
// Products:
//   vector<reco::PFJet>           two hemisphere jets (empty if no inputs)
//   edm::ValueMap<float> "thrust" the transverse thrust T (same value for both)
//   edm::ValueMap<float> "axis"   signed axis coordinate: +phi_T or phi_T-pi
//                                 per hemisphere (modulo convention of scan)
//
// Input "src" is any std::vector of candidates. When "applyWeight" is true, the
// per-candidate weights from the ValueMap<float> "srcWeights" (keyed on the
// input collection, e.g. PUPPI weights) are folded into the 4-momenta used for
// the thrust-axis scan, the hemisphere assignment, and the jet sums - the same
// convention as VirtualJetProducer's applyWeight/srcWeights. The jet daughters
// always reference the original (unweighted) candidates.

#include "FWCore/Framework/interface/stream/EDProducer.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Utilities/interface/isFinite.h"

#include "DataFormats/Candidate/interface/Candidate.h"
#include "DataFormats/Candidate/interface/CandidateFwd.h"
#include "DataFormats/JetReco/interface/PFJet.h"
#include "DataFormats/JetReco/interface/PFJetCollection.h"
#include "DataFormats/Common/interface/ValueMap.h"
#include "RecoJets/JetProducers/interface/JetSpecific.h"

#include <cmath>
#include <memory>
#include <vector>

class ThrustHemisphereJetProducer : public edm::stream::EDProducer<> {
public:
  explicit ThrustHemisphereJetProducer(const edm::ParameterSet& iConfig);
  ~ThrustHemisphereJetProducer() override {}

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);

  void produce(edm::Event& iEvent, const edm::EventSetup& iSetup) override;

private:
  double thrustPhiTransverse(const std::vector<std::pair<edm::Ptr<reco::Candidate>, double>>& cands,
                             double& thrustValue) const;

  const edm::EDGetTokenT<reco::CandidateView> srcToken_;
  const bool applyWeight_;                       // fold srcWeights into the candidates
  const edm::EDGetTokenT<edm::ValueMap<float>> weightsToken_;  // only set if applyWeight_
  const double inputEtMin_;   // min et for input candidates
  const double inputEMin_;    // min energy for input candidates
  const double jetPtMin_;     // min pt of output hemisphere jets
  const int nScanSteps_;      // number of azimuthal steps for the thrust-axis scan
};

ThrustHemisphereJetProducer::ThrustHemisphereJetProducer(const edm::ParameterSet& iConfig)
    : srcToken_(consumes<reco::CandidateView>(iConfig.getParameter<edm::InputTag>("src"))),
      applyWeight_(iConfig.getParameter<bool>("applyWeight")),
      weightsToken_(!applyWeight_
                        ? edm::EDGetTokenT<edm::ValueMap<float>>()
                        : consumes<edm::ValueMap<float>>(iConfig.getParameter<edm::InputTag>("srcWeights"))),
      inputEtMin_(iConfig.getParameter<double>("inputEtMin")),
      inputEMin_(iConfig.getParameter<double>("inputEMin")),
      jetPtMin_(iConfig.getParameter<double>("jetPtMin")),
      nScanSteps_(iConfig.getParameter<int>("nScanSteps")) {
  produces<reco::PFJetCollection>();
  produces<edm::ValueMap<float>>("thrust");
  produces<edm::ValueMap<float>>("axis");
}

// scan phi in [0, pi) and return the azimuth maximizing the transverse thrust
double ThrustHemisphereJetProducer::thrustPhiTransverse(
    const std::vector<std::pair<edm::Ptr<reco::Candidate>, double>>& cands, double& thrustValue) const {
  double bestT = -1, bestPhi = 0;
  for (int k = 0; k < nScanSteps_; ++k) {
    double ph = M_PI * k / nScanSteps_;
    double c = std::cos(ph), s = std::sin(ph);
    double num = 0, den = 0;
    for (const auto& pw : cands) {
      double w = pw.second;
      double px = pw.first->px() * w, py = pw.first->py() * w;
      num += std::fabs(px * c + py * s);
      den += pw.first->pt() * w;
    }
    double T = den > 0 ? num / den : 0;
    if (T > bestT) {
      bestT = T;
      bestPhi = ph;
    }
  }
  thrustValue = bestT;
  return bestPhi;
}

void ThrustHemisphereJetProducer::produce(edm::Event& iEvent, const edm::EventSetup&) {
  edm::Handle<reco::CandidateView> inputsHandle;
  iEvent.getByToken(srcToken_, inputsHandle);

  edm::Handle<edm::ValueMap<float>> weightsHandle;
  if (applyWeight_)
    iEvent.getByToken(weightsToken_, weightsHandle);

  // collect accepted input candidates (list of pairs: candidate, weight);
  // the weight is folded into the 4-momentum used for the scan, the hemisphere
  // assignment and the jet sums; the cuts are applied on the weighted kinematics
  std::vector<std::pair<edm::Ptr<reco::Candidate>, double>> cands;
  for (size_t i = 0; i < inputsHandle->size(); ++i) {
    auto cand = inputsHandle->ptrAt(i);
    double w = applyWeight_ ? (*weightsHandle)[cand] : 1.0;
    if (w <= 0)
      continue;
    double wpx = cand->px() * w, wpy = cand->py() * w, wpz = cand->pz() * w, we = cand->energy() * w;
    double wpt = std::hypot(wpx, wpy);
    if (edm::isNotFinite(wpt) || wpt < 1e-10)
      continue;  // guard: pt=0 trivializes the projection
    if (we < inputEMin_)
      continue;
    if (w * cand->et() < inputEtMin_)
      continue;
    cands.emplace_back(cand, w);
  }

  auto jets = std::make_unique<reco::PFJetCollection>();

  std::vector<float> thrustVals, axisVals;
  if (!cands.empty()) {
    double thrustT = 0;
    double phiT = thrustPhiTransverse(cands, thrustT);
    double c = std::cos(phiT), s = std::sin(phiT);

    // split candidates into the two hemispheres
    std::vector<edm::Ptr<reco::Candidate>> sides[2];
    reco::Particle::LorentzVector p4[2];
    for (const auto& pw : cands) {
      const auto& p = pw.first;
      double w = pw.second;
      int side = (p->px() * w * c + p->py() * w * s) >= 0 ? 0 : 1;
      sides[side].push_back(p);
      p4[side] += p->p4() * w;
    }

    for (int side = 0; side < 2; ++side) {
      if (p4[side].pt() < jetPtMin_)
        continue;
      reco::PFJet jet(p4[side], reco::Particle::Point(0, 0, 0), reco::PFJet::Specific());
      std::vector<reco::CandidatePtr> constituents;
      constituents.reserve(sides[side].size());
      for (const auto& p : sides[side])
        constituents.push_back(reco::CandidatePtr(p));
      reco::writeSpecific(jet, p4[side], reco::Particle::Point(0, 0, 0), constituents);
      jets->push_back(jet);
      thrustVals.push_back(thrustT);
      // hemisphere axis: normal direction for side 0, opposite for side 1
      axisVals.push_back(side == 0 ? phiT : phiT - M_PI);
    }
  }
  // jets stay in hemisphere order: [0] = along +n, [1] = along -n
  edm::OrphanHandle<reco::PFJetCollection> oh = iEvent.put(std::move(jets));

  auto thrustMap = std::make_unique<edm::ValueMap<float>>();
  auto axisMap = std::make_unique<edm::ValueMap<float>>();
  {
    edm::ValueMap<float>::Filler tf(*thrustMap), af(*axisMap);
    tf.insert(oh, thrustVals.begin(), thrustVals.end());
    af.insert(oh, axisVals.begin(), axisVals.end());
    tf.fill();
    af.fill();
  }
  iEvent.put(std::move(thrustMap), "thrust");
  iEvent.put(std::move(axisMap), "axis");
}

void ThrustHemisphereJetProducer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
  edm::ParameterSetDescription desc;
  desc.add<edm::InputTag>("src", edm::InputTag("particleFlow"));
  desc.add<bool>("applyWeight", false);
  desc.add<edm::InputTag>("srcWeights", edm::InputTag(""));
  desc.add<double>("inputEtMin", 0.0);
  desc.add<double>("inputEMin", 0.0);
  desc.add<double>("jetPtMin", 0.0);
  desc.add<int>("nScanSteps", 360);
  descriptions.add("thrustHemisphereJets", desc);
}

DEFINE_FWK_MODULE(ThrustHemisphereJetProducer);
