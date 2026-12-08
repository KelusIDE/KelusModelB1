// Kani Shape 1 learned its two-word names with a space ("name tag"). The joined spelling people often type ("nametag") made it
// build another object (a key), so joined and hyphenated spellings of those names are spaced out before the model reads a request.
// List made from data/shape_families.py: each joined word, then where its space goes (the first word).
const JOINED = `alienspaceship=alien anglebracket=angle archbridge=arch armytank=army arrowshape=arrow awardcup=award babydragon=baby babyelephant=baby
babypenguin=baby ballbearing=ball bandring=band barnowl=barn barstool=bar baseplate=base bathduck=bath battleaxe=battle beltpulley=belt
bigpencil=big biscuitcutter=biscuit bluewhale=blue boatpropeller=boat boltnut=bolt bookstopper=book butthinge=butt cableclip=cable
cableholder=cable campingtent=camping candleholder=candle candlestand=candle carwheel=car castletower=castle ceramicvase=ceramic
cerealbowl=cereal chainlink=chain champagneglass=champagne chessbishop=chess chessking=chess chessknight=chess chesspawn=chess
chessqueen=chess chessrook=chess christmastree=christmas clawhammer=claw coathook=coat coconuttree=coconut coffeecoaster=coffee
coffeecup=coffee coffeemug=coffee coffeetable=coffee coiledsnake=coiled coilspring=coil compartmenttray=compartment controlknob=control
cookiecutter=cookie cookieman=cookie coolingfins=cooling cordholder=cord cornerbracket=corner crescentmoon=crescent crystalcluster=crystal
crystalgem=crystal cupcoaster=cup cutebear=cute cutedragon=cute cutemonster=cute cuteoctopus=cute cuterobot=cute cutewhale=cute
desertcactus=desert deskcup=desk deskorganizer=desk desktray=desk diamondgem=diamond diningchair=dining diningtable=dining
dinnerplate=dinner dividedtray=divided dollhousebed=dollhouse dollhousechair=dollhouse dollhousesofa=dollhouse dominotile=domino
donutshape=donut doorhinge=door doorkey=door doorsign=door drawerknob=drawer drawerorganizer=drawer drinkcoaster=drink drinkingcup=drinking
dronepropeller=drone dutchwindmill=dutch easterbunny=easter eggtimer=egg egyptianpyramid=egyptian evergreentree=evergreen
fairymushroom=fairy fanblade=fan fingerring=finger firedragon=fire firtree=fir flashbolt=flash flatarrow=flat flatheart=flat flatspiral=flat
flatstar=flat flatwasher=flat floatingshelf=floating flowerpot=flower flowervase=flower fluffycloud=fluffy flyingsaucer=flying
frostysnowman=frosty fruitbowl=fruit gamecoin=game gamedice=game gardenbench=garden gardenmarker=garden gardensnail=garden gardentag=garden
gearwheel=gear gingerbreadman=gingerbread gingerbreadperson=gingerbread glassbottle=glass greektemple=greek greyalien=grey haircomb=hair
halloweenghost=halloween halloweenpumpkin=halloween halloweenskull=halloween handbell=hand headphoneholder=headphone
headphonestand=headphone headsetstand=headset heartshape=heart hexagonalprism=hexagonal hexagonblock=hexagon hexbolt=hex hexnut=hex
hexprism=hex hexstandoff=hex highrise=high hollowcylinder=hollow hollowpipe=hollow hoseclamp=hose humanskull=human icehouse=ice
ipadstand=ipad iphonestand=iphone jewelryring=jewelry keyfob=key keyringtag=keyring keytag=key kingcrown=king kitchenfunnel=kitchen
knightshield=knight knightsword=knight laptopriser=laptop laptopstand=laptop lbracket=l letterstamp=letter lightningbolt=lightning
littlemonster=little littlemouse=little loveheart=love machinescrew=machine mapleleaf=maple measuringruler=measuring medievalcastle=medieval
milkingstool=milking mixingbowl=mixing mobilestand=mobile mountingplate=mounting namesign=name nametag=name notebookriser=notebook
officetower=office oldkey=old oldwindmill=old openbox=open palmtree=palm parkbench=park partsorganizer=parts pencilcup=pencil
pencilholder=pencil pencup=pen penholder=pen phoneholder=phone phonestand=phone pickuptruck=pickup piggybank=piggy pillshape=pill
pinetree=pine pipeclamp=pipe plaincup=plain plantlabel=plant plantmarker=plant plantpot=plant pocketcomb=pocket pointycone=pointy
pokerchip=poker pretzelknot=pretzel prizetrophy=prize puptent=pup quartzcrystal=quartz queencrown=queen racecar=race redapple=red
ringshape=ring rollerbearing=roller roundball=round roundpeg=round roundpost=round roundshield=round rowboat=row rubberduck=rubber
rubberstamp=rubber sandbucket=sand sandtimer=sand schoolbus=school seaturtle=sea servingtray=serving shelfbracket=shelf
shelvingunit=shelving shortsword=short simpleflower=simple singlebed=single sittingcat=sitting skeletonkey=skeleton smallbell=small
smallboat=small smallhouse=small smallshelf=small smalltable=small snowhouse=snow soapdish=soap soapholder=soap soaptray=soap soupbowl=soup
spacerocket=space spacerring=spacer spinningtop=spinning spintop=spin spiralramp=spiral spookyghost=spooky spookyskull=spooky
sportscar=sports spurgear=spur squareblock=square squarepyramid=square starfighter=star starshape=star steamlocomotive=steam
steamtrain=steam stonebridge=stone stonetower=stone storagebin=storage storagebox=storage storagejar=storage straightedge=straight
stuffedbear=stuffed succulentpot=succulent tabletholder=tablet tabletstand=tablet tallbuilding=tall tallvase=tall teamug=tea teddybear=teddy
threadedbolt=threaded toptoy=top torusknot=torus towelhook=towel toybed=toy toyboat=toy toybus=toy toycar=toy toycastle=toy toychair=toy
toycouch=toy toydinosaur=toy toydog=toy toyelephant=toy toyhammer=toy toyhelicopter=toy toyhouse=toy toymouse=toy toyplane=toy toyrobot=toy
toyrocket=toy toysubmarine=toy toysword=toy toytank=toy toytrain=toy toytruck=toy toywheel=toy trainengine=train treefrog=tree treeleaf=tree
trefoilknot=trefoil triangleprism=triangle triangularprism=triangular trinketbox=trinket tropicalfish=tropical tubeclamp=tube
valettray=valet vikingshield=viking volumeknob=volume vpulley=v wallhook=wall wallshelf=wall watchtower=watch waterbottle=water
weddingring=wedding winebottle=wine wineglass=wine winnercup=winner winnermedal=winner wireclip=wire wiseowl=wise woodenbarrel=wooden
woodenchair=wooden woodenpencil=wooden wristband=wrist yellowsubmarine=yellow`;

const CUT = new Map(JOINED.split(/\s+/).map(pair => {
  const [word, first] = pair.split('=');
  return [word, first.length];
}));

// Everyday words for objects Kani Shape learned under another name, so "make a lamp" reaches it as "make a lantern" instead
// of going to the chat model (which searched the web for it). "lamp shade" and "lampshade" are names it knows already.
const SAME = [
  [/\b(?:(?:desk|table|bedside|night|floor|oil) )?lamp(s?)\b(?![ -]?shades?\b)/gi, (_m, plural) => `lantern${plural}`],
];

/**
 * The request with "nametag", "name-tag" and "nametags" written as "name tag(s)", and everyday names Kani Shape knows
 * under another name ("lamp") written as that name ("lantern"). Other words, and words in quotes, stay as they are.
 */
export function spacedNames(text) {
  return text.split(/("[^"]*"|“[^”]*”)/).map((part, i) => i % 2 ? part : SAME.reduce((t, [find, put]) => t.replace(find, put), spaced(part))).join('');
}

function spaced(text) {
  return text.replace(/\b([a-z]+)(?:-([a-z]+))?\b/gi, (match, first, second) => {
    const word = (first + (second ?? '')).toLowerCase();
    const plural = !CUT.has(word) && word.endsWith('s') && CUT.has(word.slice(0, -1));
    const cut = CUT.get(plural ? word.slice(0, -1) : word);
    if (!cut || (second && first.length !== cut)) return match;
    const letters = first + (second ?? '');
    return letters.slice(0, cut) + ' ' + letters.slice(cut);
  });
}
