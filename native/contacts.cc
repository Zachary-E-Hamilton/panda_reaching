#include <cstdint>
#include <vector>

#include <gz/sim/EntityComponentManager.hh>
#include <gz/sim/components/ContactSensorData.hh>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using gz::sim::Entity;
using gz::sim::EntityComponentManager;
using gz::sim::components::ContactSensorData;

// Read contacts from the last physics step.
void enable_contacts(EntityComponentManager &ecm,
                     const std::vector<Entity> &collisions) {
  for (const auto entity : collisions) {
    if (!ecm.Component<ContactSensorData>(entity))
      ecm.CreateComponent(entity, ContactSensorData());
  }
}

bool has_contact(const EntityComponentManager &ecm,
                 const std::vector<Entity> &collisions) {
  for (const auto entity : collisions) {
    const auto *contacts = ecm.Component<ContactSensorData>(entity);
    if (contacts && contacts->Data().contact_size() > 0)
      return true;
  }
  return false;
}

PYBIND11_MODULE(_contacts, module) {
  module.def("enable_contacts", &enable_contacts);
  module.def("has_contact", &has_contact);
}
