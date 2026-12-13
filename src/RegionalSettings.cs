namespace Aetherform;

internal sealed partial class ShapeRuntime
{
    private static readonly string[] Full=["Off","Restrained","Natural","Soft","Bouncy","Very Bouncy","Lively","Jiggly","Comical"];
    private static readonly Axis Weight=new("weightMode","Stomach response",["Off","Gentle","Derived"],"Off",false);
    internal static string WeightMode(Dictionary<string,string> state,string layout)=>layout=="female"?Pick(state,layout,Weight):"Off";
    internal static IEnumerable<Axis> Regions(Dictionary<string,string> state,string layout)
    {
        if(layout=="")yield break;
        bool female=layout=="female";
        yield return female?new("breasts","Breasts",Full,"Natural",false):new("chest","Chest",Full[..4],"Natural",false);
        yield return new("butt","Butt",Full,"Natural",false);
        yield return new("thighs","Thighs",Full[..4],"Natural",false);
        if(female)
        {
            yield return Weight;
            if(WeightMode(state,layout)!="Off")yield return new("stomach","Stomach movement",Full[..4],"Natural",false);
        }
        else yield return new("genitals","Genitals",Full[..3],"Natural",false);
    }
    internal static string Caption(string value)=>value switch
    {
        "Gentle"=>"Subtle (half strength)", "Derived"=>"Full strength",
        "Off"=>"Off", "Restrained"=>"Restrained · minimal movement", "Natural"=>"Natural · balanced",
        "Soft"=>"Soft · gentle movement", "Bouncy"=>"Bouncy · pronounced bounce",
        "Very Bouncy"=>"Very Bouncy · strong bounce", "Lively"=>"Lively · energetic",
        "Jiggly"=>"Jiggly · sustained motion", "Comical"=>"Comical · exaggerated", _=>value
    };
}
