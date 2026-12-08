// "Kani Otter 4.12 + Shape 1" chats with Otter 4.12 and hands a request for a 3D object to Kani Shape 1. A request is a making word
// at the start ("make me a mug", "can you build a robot") with one of Shape 1's object names, or anything that asks for 3D or STL
// with an object. Questions, code and writing stay with Otter: "how do I build a bridge", "make a table of my grades".
// Names from data/shape_families.py and Kani Shape 2's game kinds in data/shape2_families.py (training names only).
const NAMES = `aeroplane | air balloon | airplane | alien | alien spaceship | angle bracket | anvil | apple | arch bridge | army tank | arrow |
arrow shape | award cup | axe | baby dragon | baby elephant | baby penguin | ball | ball bearing | band ring | bangle | bar stool |
barn owl | barrel | base plate | bath duck | battle axe | bear | bearing | bed | beetle car | bell | belt pulley | bench | big pencil |
bin | biplane | biscuit cutter | bishop chess piece | blacksmith anvil | blob monster | block | blue whale | boat | boat propeller | bolt |
bolt nut | bomb | bonfire | boo ghost | book end | book stopper | bookcase | bookend | bookshelf | bottle | boulder | bowl | box |
box and lid | box crate | box with a lid | bracelet | bridge | brontosaurus | bucket | bunny | burger | bus | bushy tree | butt hinge |
cable clip | cable holder | cactus | cactus plant | camp fire | campfire | camping lantern | camping tent | candle holder | candle stand |
candlestick | capsule | car | car wheel | cartoon airplane | cartoon balloon | cartoon boat | cartoon bomb | cartoon burger | cartoon car |
cartoon cupcake | cartoon ghost | cartoon helicopter | cartoon house | cartoon mushroom | cartoon plane | cartoon robot | cartoon rocket |
cartoon snowman | cartoon train | cartoon tree | cartoon vehicle | castle | castle tower | cat | catch all tray | ceramic vase |
cereal bowl | chain | chain link | chair | chalice | champagne glass | cheeseburger | chess bishop | chess castle piece | chess king |
chess knight | chess pawn | chess pawn piece | chess queen | chess rook | chest | chopper | christmas tree | claw hammer | cloud |
clownfish | coaster | coat hook | cobra | coconut tree | coffee coaster | coffee cup | coffee mug | coffee table | cog | cogwheel | coil |
coil spring | coiled snake | coin | collectible star | comb | compartment tray | cone | conifer | container | control knob |
cookie cutter | cookie man | cooling fins | cord holder | corner bracket | cottage | couch | cozy house | crate | crescent |
crescent moon | crown | crystal | crystal cluster | crystal gem | crystals | cube | cup | cup coaster | cup with a handle | cupcake |
cute bear | cute cactus | cute car | cute dragon | cute ghost | cute monster | cute octopus | cute robot | cute slime | cute whale |
cylinder | d6 | daisy | desert cactus | desk | desk cup | desk name plate | desk organizer | desk phone stand | desk tray | diamond |
diamond gem | dice | dice shaped cube | die | dining chair | dining table | dinner plate | dinosaur | diplodocus | direction sign | dish |
divided tray | dog | doggo | dollhouse bed | dollhouse chair | dollhouse sofa | domino | domino tile | donut | donut shape | door hinge |
door key | door sign | double decker bus | doughnut | dragon | drawer knob | drawer organizer | dreidel | drink coaster | drinking cup |
droid | drone propeller | duck | duckie | duckling | dutch windmill | easter bunny | egg timer | egyptian pyramid | eight sided die shape |
elephant | evergreen tree | fairy mushroom | fairy wand | fan blade | fantasy axe | fantasy sword | fantasy tower | finger ring |
fir tree | fire dragon | fire pit | fish | five pointed star | flash bolt | flat arrow | flat heart | flat plate with holes | flat spiral |
flat star | flat washer | floating shelf | flower | flower pot | flower vase | fluffy cloud | flying saucer | forge anvil | fort | frog |
frosted cupcake | frosted donut | frosty snowman | fruit bowl | funnel | game axe | game bomb | game coin | game dice | game heart |
game house | game star | game sword | garden bench | garden marker | garden snail | garden tag | gear | gear wheel | gelato | gem cluster |
gemstone | ghost | gingerbread man | gingerbread person | glass bottle | goblet | gold coin | gold star | gold trophy | goldfish |
greek temple | grey alien | hair comb | halloween ghost | halloween pumpkin | halloween skull | hamburger | hammer | hand bell | hare |
hatchet | headphone holder | headphone stand | headset stand | health heart | health potion | heart | heart pickup | heart shape |
heat sink | heatsink | heli | helicopter | helix | hex bolt | hex nut | hex prism | hex standoff | hexagon block | hexagonal prism |
high rise | hinge | hollow cylinder | hollow pipe | hook | horse chess piece | hose clamp | hot air balloon | hourglass | house |
human skull | ice cream | ice cream cone | ice house | igloo | ipad stand | iphone stand | iron anvil | jack o lantern | jar |
jar with a lid | jelly slime | jet | jewelry ring | katana | keg | key | key fob | key tag | keychain | keyring tag | king chess piece |
king crown | kitchen funnel | kitten | kitty | knight chess piece | knight shield | knight sword | knob | l bracket | lamp shade |
lampshade | lantern | laptop riser | laptop stand | leaf | letter stamp | light house | lighthouse | lightning bolt | link of a chain |
little boat | little car | little house | little monster | little mouse | little robot | locomotive | long neck dinosaur | long sword |
loot chest | lorry | love heart | low poly tree | machine screw | magic crystal | magic mushroom | magic potion | magic wand |
mana potion | maple leaf | martian | measuring ruler | medal | medallion | medieval castle | milking stool | mixing bowl | mobile stand |
monster | moon | mounting plate | mouse | muffin | mug | mushroom | name sign | name tag | nameplate | notebook riser | nut | oak barrel |
oak tree | octahedron | octopus | office tower | oil lantern | old key | old lantern | old windmill | open box | open end wrench |
open top box | owl | pail | palm tree | park bench | parthenon | parts organizer | pawn | pebble | pen cup | pen holder | pencil |
pencil cup | pencil holder | pendant lamp shade | penguin | phone holder | phone stand | pickup truck | pig | piggy | piggy bank | pill |
pill shape | pine tree | pipe | pipe clamp | pirate chest | plain cup | plane | plant label | plant marker | plant pot | planter | plate |
plate with holes | pocket comb | pointy cone | poker chip | pot for plants | potion | potion bottle | potted cactus | power star |
pretzel knot | prize cup | prize trophy | prop plane | propeller | propeller plane | pulley | pumpkin | pup tent | puppy | pyramid |
quartz crystal | queen chess piece | queen crown | rabbit | race car | red apple | red mushroom | right angle bracket | ring shape |
robot | rock | rocket | rocket ship | rocketship | roller bearing | rook | round ball | round bomb | round peg | round post |
round shield | round tree | row boat | rubber duck | rubber ducky | rubber stamp | ruler | saguaro | sail boat | sailboat | sand bucket |
sand timer | saucer | sauropod | school bus | sci fi ship | screw | screw driver | screwdriver | sea turtle | serving tray | shelf |
shelf bracket | shelving unit | shield | short sword | sign | sign post | signboard | signpost | simple flower | single bed | sitting cat |
six sided die | skeleton key | skull | skyscraper | sleeve | slime | slime monster | small bell | small boat | small box with lid |
small house | small shelf | small table | snail | snake | snow house | snow man | snowman | soap dish | soap holder | soap tray | sofa |
soft serve | soup bowl | space rocket | space ship | spacer | spacer ring | spaceship | spanner | sphere | spin top | spinning coin |
spinning top | spiral | spiral ramp | spooky ghost | spooky skull | sports car | spring | sprinkle donut | spur gear | square block |
square pyramid | squid | stamp | standoff | star | star fighter | star pickup | star shape | star wand | starship | steam locomotive |
steam train | stone | stone bridge | stone tower | stool | storage bin | storage box | storage jar | straight edge | stuffed bear |
stunt plane | submarine | succulent pot | supply crate | sword | t rex | table | tablet holder | tablet stand | tall building | tall vase |
tank | tea mug | tea pot | teapot | teddy bear | temple | tent | threaded bolt | three legged stool | thunderbolt | tiara | toad |
toadstool | token | top toy | tortoise | torus | torus knot | towel hook | tower | toy bed | toy boat | toy bus | toy car | toy castle |
toy chair | toy couch | toy dinosaur | toy dog | toy duck | toy elephant | toy hammer | toy helicopter | toy house | toy mouse |
toy plane | toy robot | toy rocket | toy submarine | toy sword | toy tank | toy train | toy truck | toy wheel | train engine | tray |
treasure chest | tree | tree frog | tree leaf | trefoil knot | trex | triangle prism | triangular prism | trinket box | trophy |
trophy cup | tropical fish | truck | tube | tube clamp | tug boat | tugboat | tulip | tumbler | turtle | ufo | v pulley | valet tray |
vase | viking axe | viking shield | village house | volume knob | wall hook | wall shelf | wand | washer | watch tower | water bottle |
wedding ring | wedge | whale | wheel | wheel with spokes | windmill | wine barrel | wine bottle | wine glass | winner cup | winner medal |
winner trophy | wire clip | wise owl | wizard tower | wizard wand | wooden barrel | wooden chair | wooden chest | wooden crate |
wooden pencil | wooden shield | wooden sign | wrench | wrist band | wyvern | yellow submarine | yo yo toy | yo-yo | yoyo`;

const escape = word => word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const OBJECT = new RegExp(`\\b(?:${NAMES.split('|').map(name => name.trim().replace(/\s+/g, ' ')).filter(Boolean)
  .sort((a, b) => b.length - a.length).map(escape).join('|')})(?:s|es)?\\b`, 'i');

const LEAD = String.raw`^(?:(?:hey|hi|ok|okay|now|also|and|then|next|so|please|pls|kani)[\s,!.]+)*`;
const ASK = new RegExp(LEAD + String.raw`(?:(?:can|could|would|will) you(?: please)? |i (?:want|need) you to |(?:let'?s|lets) |please |pls )?`
  + String.raw`(?:make|build|create|design|print|generate|sculpt|craft|give me|model)\b`, 'i');
const QUESTION = new RegExp(LEAD + String.raw`(?:how|what|why|who|when|where|which|whats|what's|is|are|do|does|did|should|explain|tell me)\b`, 'i');
const THREE_D = /\b(?:3d|3-d|stl|glb|gltf|3d[- ]print(?:ed|able|ing)?|printable)\b/i;
// "a 3D cat", "3D model of a cat": an object Shape 1 may not know by name, which it can turn down itself.
const THREE_D_THING = /\b(?:an?|the|my)\s+(?:3d|3-d|printable|stl)\s+(?!models?\b|prints?\b|files?\b|things?\b|objects?\b|printers?\b)[a-z]|\b(?:3d|stl)\s+(?:model|print|file|version)s?\s+of\s+(?:an?\s+|the\s+|my\s+)?[a-z]/i;
// Making words that mean writing or code here ("make a table of", "build a binary tree in Python", "create a React hook").
const NOT_OBJECTS = /\b(?:code|coding|program|programs|python|javascript|typescript|java|html|css|sql|c\+\+|rust|function|class|script|app|website|web ?page|api|database|docker|kubernetes|react|node|linux|terminal|command|git|github|json|csv|excel|spreadsheet|markdown|array|binary|algorithm|data|tables? (?:of|about|showing|comparing|listing)|compar(?:e|es|ing)|versus|vs|rows|columns|chart|graph|diagram|list|plan|schedule|essay|story|poem|song|lyrics|letter|email|recipe|bake|baking|cook|cooking|meal|budget|presentation|slides|resume|quiz|game|crypto|blockchain|wallet|password|account|logo|drawing|picture|image|svg)\b/i;

/** True when the message asks for a 3D object. `afterShape`: the reply before it was a 3D object, so a bare "a cat" means another one. */
export function wantsShape(text, afterShape = false) {
  const ask = text.trim();
  // "a potion for my game", "game asset: crate": a game object, not a request to make a game.
  const plain = ask.replace(/\b(?:for (?:my|a|our|the) (?:game|level|scene)|(?:game|level)[- ](?:assets?|ready|props?|objects?|items?|models?))\b/gi, ' ');
  if (!ask || ask.length > 300 || QUESTION.test(ask) || NOT_OBJECTS.test(plain)) return false;
  const object = OBJECT.test(ask);
  if (THREE_D.test(ask)) return object || THREE_D_THING.test(ask);
  if (ASK.test(ask)) return object;
  return afterShape && object && ask.split(/\s+/).length <= 6;
}

/** True when a reply is a Kani Shape program. */
export const isShapeReply = reply => /```[ \t]*shape\b/.test(reply);
