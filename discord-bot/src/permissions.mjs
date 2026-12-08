// Who may change the playlist: the server owner, and anyone with a role named like "Owner" or "Co-Owner"
// (case, spaces, dashes and emoji ignored; the names can be changed with STAFF_ROLES).

export const DEFAULT_STAFF_ROLES = ['Owner', 'Co-Owner'];

const squash = name => String(name).toLowerCase().replace(/[^a-z0-9]/g, '');

export function isStaff({ userId, ownerId, roleNames = [] }, staffRoles = DEFAULT_STAFF_ROLES) {
  if (userId && userId === ownerId) return true;
  const wanted = new Set(staffRoles.map(squash).filter(Boolean));
  return roleNames.some(name => wanted.has(squash(name)));
}

/** Role names of a discord.js GuildMember, or of the raw member an interaction can carry (role ids only). */
export function roleNamesOf(member, guild) {
  if (!member) return [];
  if (member.roles?.cache) return member.roles.cache.map(role => role.name);
  if (Array.isArray(member.roles)) return member.roles.map(id => guild?.roles?.cache?.get(id)?.name).filter(Boolean);
  return [];
}
